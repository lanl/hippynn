import pytest
import torch

from hippynn.custom_kernels.env.env_pytorch import envsum
from hippynn.custom_kernels.registry import MessagePassingKernels, TensorMessagePassingKernels
from hippynn.custom_kernels.tensor_env import tensor_env_pytorch

from conftest import requires_cuda

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")
if torch.backends.mps.is_available():
    DEVICES.append("mps")

# The pytorch and envsum names both use the active envsum. See test_tensor_envsum_using_envsum.
TEST_KERNELS = [k for k in TensorMessagePassingKernels.get_available_implementations(hidden=True) if k not in ("pytorch", "envsum")]


def make_inputs(n_atom, n_pair, n_tensor, n_nu, n_feat, cuda_status, dtype=torch.float64):
    device = torch.device("cuda" if cuda_status else "cpu")
    gen = torch.Generator().manual_seed(0)
    # Unique pairs: on CPU tensor_envsum falls back to the active envsum, which may be the sparse one, which requires them.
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


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("implementation", TEST_KERNELS)
@pytest.mark.parametrize("sizes", [(30, 400, 25, 9, 130), (5, 0, 4, 3, 5)])
def test_tensor_envsum_correct(implementation, device, sizes):
    tensor_envsum = TensorMessagePassingKernels.get_implementation(implementation).tensor_envsum
    if device != "mps":
        inputs = make_inputs(*sizes, cuda_status=device == "cuda")
        torch.testing.assert_close(tensor_envsum(*inputs), outer_product_envsum(*inputs))
        return

    # Metal has no double precision, so compare values and gradients with the CPU in single precision.
    *values, pair_first, pair_second = make_inputs(*sizes, cuda_status=False, dtype=torch.float32)
    # Use the signs of the inputs, so that the sums are exact regardless of reduction order.
    values = [t.detach().sign() for t in values]

    def evaluate(fn, device):
        tensors, sense, features, i, j = (t.to(device) for t in (*values, pair_first, pair_second))
        args = [t.requires_grad_() for t in (tensors, sense, features)]
        result = fn(*args, i, j)
        grads = torch.autograd.grad(result.square().sum(), args)
        return [t.cpu() for t in (result, *grads)]

    torch.testing.assert_close(evaluate(tensor_envsum, "mps"), evaluate(outer_product_envsum, "cpu"))


@pytest.mark.parametrize("implementation", MessagePassingKernels.get_available_implementations(hidden=True))
@pytest.mark.parametrize("sizes", [(30, 400, 25, 9, 130), (5, 0, 4, 3, 5)])
def test_tensor_envsum_using_envsum(implementation, sizes):
    """Packages without their own tensor_envsum, e.g. numba, use envsum on the outer product."""
    kernels = MessagePassingKernels.get_implementation(implementation)
    inputs = make_inputs(*sizes, cuda_status=False)
    torch.testing.assert_close(tensor_env_pytorch.tensor_envsum(*inputs, envsum=kernels.envsum), outer_product_envsum(*inputs))


@pytest.mark.slow
@requires_cuda
@pytest.mark.parametrize("implementation", TEST_KERNELS)
def test_compiled_tensor_envsum(implementation):
    """Check that tensor_envsum compiles without graph breaks when atom features are fixed.

    Compare the output and the gradients with respect to the pair tensors and
    sensitivities against envsum applied to their explicit outer product.
    """
    tensor_envsum = TensorMessagePassingKernels.get_implementation(implementation).tensor_envsum
    compiled = torch.compile(tensor_envsum, fullgraph=True)
    tensors, sense, features, i, j = make_inputs(5, 12, 3, 2, 4, cuda_status=True)
    args = tensors, sense, features.detach(), i, j
    result = compiled(*args)
    expected = outer_product_envsum(*args)
    torch.testing.assert_close(result, expected)
    g = torch.randn_like(expected)
    torch.testing.assert_close(torch.autograd.grad(result, args[:2], g), torch.autograd.grad(expected, args[:2], g))


@requires_cuda
@pytest.mark.parametrize("implementation", TEST_KERNELS)
def test_tensor_envsum_gradients(implementation):
    tensor_envsum = TensorMessagePassingKernels.get_implementation(implementation).tensor_envsum
    tensors, sense, features, pair_first, pair_second = make_inputs(5, 12, 3, 2, 4, cuda_status=True)
    features = features.t().contiguous().t()  # Check mixed derivatives for noncontiguous inputs.
    fn = lambda t, s, f: tensor_envsum(t, s, f, pair_first, pair_second)
    assert torch.autograd.gradcheck(fn, (tensors, sense, features))
    assert torch.autograd.gradgradcheck(fn, (tensors, sense, features))
