from types import SimpleNamespace

import pytest

import torch
import hippynn

from hippynn.custom_kernels import CUSTOM_KERNELS_AVAILABLE, _RECOMMENDED_CUSTOM_KERNELS

CUDA_STATUSES = [False]
if torch.cuda.is_available():
    CUDA_STATUSES.append(True)

TEST_KERNELS = list(set(list(CUSTOM_KERNELS_AVAILABLE) + list(_RECOMMENDED_CUSTOM_KERNELS)))

KERNEL_PARAMETRIZATION = []
for kname in TEST_KERNELS:
    skip = kname not in CUSTOM_KERNELS_AVAILABLE
    marks = pytest.mark.skipif(skip, reason=f"envsum kernels implementation {kname!r} not available")
    KERNEL_PARAMETRIZATION.append(pytest.param(kname, marks=marks))


from hippynn.custom_kernels.env.env_pytorch import envsum, sensesum, featsum
from hippynn.custom_kernels.registry import MessagePassingKernels
from hippynn.custom_kernels.utils import clear_pair_cache, csr_pointers_cached, resort_pairs, resort_pairs_cached


def test_pair_sort_after_inference():
    clear_pair_cache()
    key = torch.tensor([2, 0, 2, 0])
    with torch.inference_mode():
        resort_pairs_cached(key, [])
    values = torch.randn(4, requires_grad=True)
    _, _, _, _, (sorted_values,) = resort_pairs_cached(key, [values])
    sorted_values.sum().backward()
    torch.testing.assert_close(values.grad, torch.ones_like(values))


@pytest.mark.parametrize("sort", [resort_pairs, resort_pairs_cached])
def test_pair_sort(sort):
    key = torch.tensor([2, 0, 2, 0])
    values = torch.arange(len(key))
    for size, ids, starts in [(None, [0, 2], [0, 2, 4]), (3, [0, 1, 2], [0, 2, 2, 4]), (4, [0, 1, 2, 3], [0, 2, 2, 4, 4])]:
        order, rows, bounds, sorted_key, (other,) = sort(key, [values], output_size=size)
        assert order.tolist() == other.tolist() == [1, 3, 0, 2]
        assert sorted_key.tolist() == [0, 0, 2, 2]
        assert rows.tolist() == ids
        assert bounds.tolist() == starts
    assert sort(key[:0], [], output_size=3)[2].tolist() == [0, 0, 0, 0]


def test_csr_pointers_cached():
    clear_pair_cache()
    key = torch.tensor([2, 0, 2, 0])
    order, ids, starts = csr_pointers_cached(key)
    assert ids.tolist() == [0, 2]
    assert starts.tolist() == [0, 2, 4]
    assert resort_pairs_cached(key.clone(), [])[0] is order
    order, ids, starts = csr_pointers_cached(key, 4)
    assert ids.tolist() == [0, 1, 2, 3]
    assert starts.tolist() == [0, 2, 2, 4, 4]
    assert resort_pairs_cached(key, [], output_size=4)[0] is order
    key[0] = 0
    order, _, starts = csr_pointers_cached(key, 4)
    assert starts.tolist() == [0, 3, 3, 4, 4]
    assert order.tolist() == [0, 1, 3, 2]


@pytest.mark.filterwarnings("ignore:.*Fake error*.")
@pytest.mark.filterwarnings("ignore:.*Compilation errored*.")
def test_register_bad_compile():
    def bad_compile(impl_function):
        raise ValueError("Fake error for testing purposes!")

    result = MessagePassingKernels(
        "bad_compiler_implementation",
        envsum_impl=envsum,
        sensesum_impl=sensesum,
        featsum_impl=featsum,
        compiler=bad_compile,
    )

    assert result is None


@pytest.fixture()
def default_envtest_args():
    args = dict(
        implementation="pytorch",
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
        compiler=None,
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
    args.no_gpu = not cuda_status
    args.no_cpu = cuda_status

    import hippynn.custom_kernels.env.test_env as test_env

    test_env.main(args)
