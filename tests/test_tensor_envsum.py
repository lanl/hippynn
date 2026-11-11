import pytest
import torch

from hippynn import custom_kernels, settings
from hippynn.custom_kernels.env.env_pytorch import envsum
from hippynn.custom_kernels.registry import TensorMessagePassingKernels

CUDA_STATUSES = [False]
if torch.cuda.is_available():
    CUDA_STATUSES.append(True)

TENSOR_KERNELS_AVAILABLE = TensorMessagePassingKernels.get_available_implementations()
# The pytorch implementation is the reference, so it is not tested against itself.
TEST_KERNELS = list(set(TENSOR_KERNELS_AVAILABLE + ["triton"]) - {"pytorch"})

KERNEL_PARAMETRIZATION = []
for kname in TEST_KERNELS:
    skip = kname not in TENSOR_KERNELS_AVAILABLE
    marks = pytest.mark.skipif(skip, reason=f"tensor_envsum implementation {kname!r} not available")
    KERNEL_PARAMETRIZATION.append(pytest.param(kname, marks=marks))


def make_inputs(n_atom, n_pair, n_tensor, n_nu, n_feat, cuda_status, dtype=torch.float64):
    device = torch.device("cuda" if cuda_status else "cpu")
    gen = torch.Generator().manual_seed(0)
    # Unique pairs, as required by the sparse implementation.
    pair_index = torch.randperm(n_atom * n_atom, generator=gen)[:n_pair].to(device)
    pair_first, pair_second = pair_index // n_atom, pair_index % n_atom
    tensors, sense = (torch.randn(n_pair, n, generator=gen, dtype=dtype).to(device) for n in (n_tensor, n_nu))
    features = torch.randn(n_atom, n_feat, generator=gen, dtype=dtype).to(device)
    for t in (tensors, sense, features):
        t.requires_grad_(True)
    return tensors, sense, features, pair_first, pair_second


def outer_product_envsum(tensors, sense, features, pair_first, pair_second):
    pair_sense = (tensors.unsqueeze(2) * sense.unsqueeze(1)).flatten(1)
    return envsum(pair_sense, features, pair_first, pair_second)


@pytest.mark.parametrize("cuda_status", CUDA_STATUSES)
@pytest.mark.parametrize("implementation", KERNEL_PARAMETRIZATION)
@pytest.mark.parametrize("sizes", [(30, 400, 25, 9, 130), (5, 0, 4, 3, 5)])
def test_tensor_envsum_correct(implementation, cuda_status, sizes):
    tensor_envsum = TensorMessagePassingKernels.get_implementation(implementation).tensor_envsum
    inputs = make_inputs(*sizes, cuda_status)
    torch.testing.assert_close(tensor_envsum(*inputs), outer_product_envsum(*inputs))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="implementations use pytorch on CPU")
@pytest.mark.parametrize("implementation", KERNEL_PARAMETRIZATION)
def test_tensor_envsum_gradients(implementation):
    tensor_envsum = TensorMessagePassingKernels.get_implementation(implementation).tensor_envsum
    tensors, sense, features, pair_first, pair_second = make_inputs(5, 12, 3, 2, 4, cuda_status=True)
    fn = lambda t, s, f: tensor_envsum(t, s, f, pair_first, pair_second)
    assert torch.autograd.gradcheck(fn, (tensors, sense, features))
    assert torch.autograd.gradgradcheck(fn, (tensors, sense, features))


@pytest.mark.skipif("triton" not in TENSOR_KERNELS_AVAILABLE, reason="triton tensor_envsum not available")
def test_tensor_envsum_follows_settings():
    old_active, old_setting = custom_kernels.CUSTOM_KERNELS_ACTIVE, settings.USE_TENSOR_ENV_KERNELS
    triton_impl, pytorch_impl = (
        TensorMessagePassingKernels.get_implementation(k).tensor_envsum for k in ("triton", "pytorch")
    )
    try:
        custom_kernels.set_custom_kernels("triton")
        assert custom_kernels.tensor_envsum is triton_impl
        custom_kernels.set_custom_kernels("pytorch")
        assert custom_kernels.tensor_envsum is pytorch_impl
        settings.USE_TENSOR_ENV_KERNELS = "triton"
        custom_kernels.set_custom_kernels("pytorch")
        assert custom_kernels.tensor_envsum is triton_impl
        settings.USE_TENSOR_ENV_KERNELS = False
        custom_kernels.set_custom_kernels("triton")
        assert custom_kernels.tensor_envsum is pytorch_impl
    finally:
        settings.USE_TENSOR_ENV_KERNELS = old_setting
        custom_kernels.set_custom_kernels(old_active)
