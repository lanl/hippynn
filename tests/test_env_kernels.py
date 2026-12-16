from types import SimpleNamespace

import pytest
import torch

from hippynn.custom_kernels.env.env_pytorch import envsum, sensesum, featsum
from hippynn.custom_kernels.registry import MessagePassingKernels
from hippynn.custom_kernels.utils import clear_pair_cache, resort_pairs_cached

CUDA_STATUSES = [False]
if torch.cuda.is_available():
    CUDA_STATUSES.append(True)

ENV_KERNELS_AVAILABLE = MessagePassingKernels.get_available_implementations()
TEST_KERNELS = sorted(set(ENV_KERNELS_AVAILABLE).union(MessagePassingKernels.recommended))

KERNEL_PARAMETRIZATION = []
for kname in TEST_KERNELS:
    skip = kname not in ENV_KERNELS_AVAILABLE
    marks = pytest.mark.skipif(skip, reason=f"envsum kernels implementation {kname!r} not available")
    KERNEL_PARAMETRIZATION.append(pytest.param(kname, marks=marks))


def test_pair_sort_after_inference():
    clear_pair_cache()
    key = torch.tensor([2, 0, 2, 0])
    with torch.inference_mode():
        resort_pairs_cached(key, [], 4)
    values = torch.randn(4, requires_grad=True)
    _, _, _, _, (sorted_values,) = resort_pairs_cached(key, [values], 4)
    sorted_values.sum().backward()
    torch.testing.assert_close(values.grad, torch.ones_like(values))


@pytest.mark.skipif("numba" not in ENV_KERNELS_AVAILABLE, reason="Requires a CPU kernel that caches pair order")
def test_envsum_after_pair_change():
    compute = MessagePassingKernels.get_implementation("numba").envsum
    i, j = torch.tensor([[2, 0, 2], [1, 2, 0]])
    args = torch.ones(3, 1), torch.tensor([[1.0], [2.0], [3.0]]), i, j
    torch.testing.assert_close(compute(*args), envsum(*args))
    i[0] = 0
    torch.testing.assert_close(compute(*args), envsum(*args))


@pytest.mark.skipif("triton" not in ENV_KERNELS_AVAILABLE, reason="Requires Triton on CUDA")
def test_envsum_after_pair_change_in_cuda_graph():
    """Replay must sort the new pairs even if we warmed up with the same buffers."""
    compute = MessagePassingKernels.get_implementation("triton").envsum
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        i, j = torch.tensor([[2, 0, 2], [1, 2, 0]], device="cuda")
        args = torch.ones(3, 1, device="cuda"), torch.arange(1.0, 4.0, device="cuda")[:, None], i, j
        compute(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = compute(*args)
        i[0] = 0
        graph.replay()
        torch.testing.assert_close(result, envsum(*args))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("implementation", [name for name in ("numba", "cupy") if name in ENV_KERNELS_AVAILABLE])
def test_sensesum_on_nondefault_stream(implementation):
    """The kernel must run after pytorch zeroes the output on the caller's stream."""
    compute = MessagePassingKernels.get_implementation(implementation).sensesum
    env = torch.ones(3, 2, 4, device="cuda")
    features = torch.ones(3, 4, device="cuda")
    i, j = torch.tensor([[0, 0, 1], [1, 2, 2]], device="cuda")
    compute(env, features, i, j)  # Compile before delaying the stream.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Delay output initialization so it would overwrite the result of
        # a kernel mistakenly launched on the default stream.
        torch.cuda._sleep(20_000_000)
        result = compute(env, features, i, j)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(result, sensesum(env, features, i, j))


@pytest.mark.skipif("numba" not in ENV_KERNELS_AVAILABLE, reason="Requires numba")
def test_compiled_envsum():
    """The two derivatives of envsum are sensesum and featsum, including for an empty pair list."""
    compute = MessagePassingKernels.get_implementation("numba").envsum
    compiled = torch.compile(compute, fullgraph=True, dynamic=True, backend="aot_eager")
    features = torch.randn(4, 3, requires_grad=True)
    i, j = torch.tensor([[2, 0, 2], [1, 2, 0]])
    for n_pairs in (3, 0):
        sense = torch.randn(n_pairs, 2, requires_grad=True)
        args = sense, features, i[:n_pairs], j[:n_pairs]
        result = compiled(*args)
        expected = envsum(*args)
        torch.testing.assert_close(result, expected)
        g = torch.randn_like(expected)
        torch.testing.assert_close(torch.autograd.grad(result, args[:2], g), torch.autograd.grad(expected, args[:2], g))


@pytest.fixture()
def default_envtest_args():
    args = dict(
        implementation="pytorch_raw",
        accelerator="cuda",
        compare_against="_pytorch_raw",
        no_correctness=False,
        no_speed=True,
        no_gpu=False,
        no_cpu=False,
        n_large=0,
        seed=0,
    )
    args = SimpleNamespace(**args)
    return args


ignore_not_importable = pytest.mark.filterwarnings("ignore:.*implementation not importable*.")


@ignore_not_importable
def test_meta_envsum_fails_when_bad(default_envtest_args):
    """
    Test that the envsum tester fails if the envsum implementation is broken.
    """

    args = default_envtest_args

    def bad_envsum_impl(*args):
        "Like real envsum, but worse!"
        real_out = envsum(*args)
        fake_out = real_out + 1e-4 * torch.rand_like(real_out)
        return fake_out

    bad_kernels = MessagePassingKernels(
        "bad_kernels",
        envsum_impl=bad_envsum_impl,
        sensesum_impl=sensesum,
        featsum_impl=featsum,
    )
    args.no_gpu = True
    args.no_cpu = False
    args.implementation = "bad_kernels"
    import hippynn.custom_kernels.env.test_env as test_env

    with pytest.raises(RuntimeError) as e:
        print("NOTE: the following is supposed to fail:")
        test_env.main(args)
    print("NOTE: the above was supposed to fail!")
    assert "Failed during envsum" in str(e.value)


@ignore_not_importable
@pytest.mark.parametrize("cuda_status", CUDA_STATUSES)
@pytest.mark.parametrize("implementation", KERNEL_PARAMETRIZATION)
def test_envsum_kernel(implementation, cuda_status, default_envtest_args):
    args = default_envtest_args
    args.implementation = implementation
    args.no_gpu = not cuda_status
    args.no_cpu = cuda_status

    import hippynn.custom_kernels.env.test_env as test_env

    test_env.main(args)
