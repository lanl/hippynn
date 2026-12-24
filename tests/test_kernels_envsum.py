import warnings
from types import SimpleNamespace

import pytest
import torch

from hippynn import custom_kernels
from hippynn.custom_kernels.env.env_pytorch import envsum, sensesum, featsum
from hippynn.custom_kernels.registry import MessagePassingKernels
from hippynn.custom_kernels.utils import clear_pair_cache, resort_pairs_cached

CUDA_STATUSES = [False]
if torch.cuda.is_available():
    CUDA_STATUSES.append(True)

ENV_KERNELS_AVAILABLE = MessagePassingKernels.get_available_implementations(hidden=True)

KERNEL_PARAMETRIZATION = []
for kname in ENV_KERNELS_AVAILABLE:
    for cuda_status in CUDA_STATUSES:
        slow = cuda_status or kname in {"pytorch_compile", "_legacy_compile", "sparse"}
        marks = pytest.mark.slow if slow else ()
        KERNEL_PARAMETRIZATION.append(pytest.param(kname, cuda_status, marks=marks))


def test_kernels_import():
    """
    Every kernel should import if its package is installed. Otherwise we only warn the user,
    and the other kernel tests would leave it out, since they use the available implementations.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        custom_kernels.populate_custom_kernel_availability()  # Tries again to import any kernels which failed.
    failures = [str(w.message) for w in caught if "could not be used" in str(w.message)]
    assert not failures, "\n".join(failures)


def test_pair_sort_after_inference():
    clear_pair_cache()
    key = torch.tensor([2, 0, 2, 0])
    with torch.inference_mode():
        resort_pairs_cached(key, [], 4)
    values = torch.randn(4, requires_grad=True)
    _, _, _, _, (sorted_values,) = resort_pairs_cached(key, [values], 4)
    sorted_values.sum().backward()
    torch.testing.assert_close(values.grad, torch.ones_like(values))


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
@pytest.mark.parametrize("implementation,cuda_status", KERNEL_PARAMETRIZATION)
def test_envsum_kernel(implementation, cuda_status, default_envtest_args):
    args = default_envtest_args
    args.implementation = implementation
    args.no_gpu = not cuda_status
    args.no_cpu = cuda_status

    import hippynn.custom_kernels.env.test_env as test_env

    test_env.main(args)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
@pytest.mark.parametrize("implementation", ["active", "mps_indexmul", "indexmul", "pytorch_raw"])
def test_envsum_kernel_mps(implementation):
    """
    The test_env checks need double precision, which Metal lacks, so compare with pytorch on the CPU.
    The active kernels are the ones selected automatically, which must also work on Apple GPUs.
    """
    kernels = custom_kernels if implementation == "active" else MessagePassingKernels.get_implementation(implementation)
    gen = torch.Generator().manual_seed(0)
    # Repeated pairs and atoms with no neighbors. Signs keep the sums exact regardless of reduction order.
    pair_first, pair_second = torch.randint(0, 7, (2, 20), generator=gen)
    sense, feat, env = (torch.randn(shape, generator=gen).sign() for shape in ((20, 3), (9, 5), (9, 3, 5)))
    for name, reference, inputs in (
        ("envsum", envsum, (sense, feat)),
        ("sensesum", sensesum, (env, feat)),
        ("featsum", featsum, (env, sense)),
    ):
        result = getattr(kernels, name)(*(t.to("mps") for t in (*inputs, pair_first, pair_second)))
        torch.testing.assert_close(result.cpu(), reference(*inputs, pair_first, pair_second), msg=lambda m: f"{name}: {m}")
