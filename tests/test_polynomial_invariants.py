import pytest
import torch

from hippynn.custom_kernels.polynomials.hop_polynomials import hop_polynomials, polynomial_derivative
from hippynn.custom_kernels.polynomials.polynomials_pytorch import calc_invariants
from hippynn.custom_kernels.registry import PolynomialKernels
from hippynn.layers.hiplayers.tensors import cmaps

from conftest import requires_cuda

POLYNOMIAL_KERNELS_AVAILABLE = PolynomialKernels.get_available_implementations()
# The pytorch implementation is the reference, so it is not tested against itself.
TEST_KERNELS = list(set(POLYNOMIAL_KERNELS_AVAILABLE + ["triton"]) - {"pytorch"})

KERNEL_PARAMETRIZATION = []
for kname in TEST_KERNELS:
    skip = kname not in POLYNOMIAL_KERNELS_AVAILABLE
    marks = pytest.mark.skipif(skip, reason=f"hop_invariants implementation {kname!r} not available")
    KERNEL_PARAMETRIZATION.append(pytest.param(kname, marks=marks))

LN_MAX = [(l_max, n_max) for l_max in range(4) for n_max in range(1, 5)]


@pytest.fixture
def triton_at_all_l_max(monkeypatch):
    """The triton implementation uses pytorch for l_max <= PYTORCH_L_MAX, where it is faster; test the kernel there too."""
    if "triton" in POLYNOMIAL_KERNELS_AVAILABLE:
        from hippynn.custom_kernels.polynomials import polynomials_triton

        monkeypatch.setattr(polynomials_triton, "PYTORCH_L_MAX", -1)


def evaluate_polynomials(x, coefs, terms, sizes, n_input):
    monomials = torch.where(terms >= 0, x[:, terms.clamp(min=0)], torch.ones_like(x[:, :1, None])).prod(dim=2)
    polynomial_ids = torch.repeat_interleave(torch.arange(len(sizes)), sizes)
    return x.new_zeros(x.shape[0], len(sizes)).index_add_(1, polynomial_ids, monomials * coefs)


def make_features(l_max, cuda_status, n_point=7, dtype=torch.float64):
    device = torch.device("cuda" if cuda_status else "cpu")
    gen = torch.Generator().manual_seed(0)
    return torch.randn(n_point, (l_max + 1) ** 2, generator=gen, dtype=dtype).to(device).requires_grad_(True)


def get_bases(features):
    return [c.to(features.device, features.dtype) for c in cmaps.values()]


@pytest.mark.parametrize("l_max,n_max", LN_MAX)
def test_hop_polynomials(l_max, n_max):
    # Unlike the tests of the implementations, this runs without CUDA, and checks the derivatives at every l_max and n_max.
    x = make_features(l_max, cuda_status=False)
    expected = calc_invariants(l_max, n_max, x, get_bases(x))
    polynomials = hop_polynomials(l_max, n_max, cmaps)
    torch.testing.assert_close(evaluate_polynomials(x, *polynomials), expected)

    grad_output = torch.randn_like(expected)
    (expected_grad,) = torch.autograd.grad(expected, x, grad_output)
    derivative = polynomial_derivative(*polynomials)
    torch.testing.assert_close(evaluate_polynomials(torch.cat([x, grad_output], dim=1), *derivative), expected_grad)


@requires_cuda
@pytest.mark.parametrize("implementation", KERNEL_PARAMETRIZATION)
@pytest.mark.parametrize("l_max,n_max", LN_MAX)
def test_hop_invariants_correct(implementation, l_max, n_max, triton_at_all_l_max):
    hop_invariants = PolynomialKernels.get_implementation(implementation).hop_invariants
    x = make_features(l_max, cuda_status=True)
    C = get_bases(x)
    torch.testing.assert_close(hop_invariants(l_max, n_max, x, C), calc_invariants(l_max, n_max, x, C))


@requires_cuda
@pytest.mark.parametrize("implementation", KERNEL_PARAMETRIZATION)
def test_hop_invariants_gradients(implementation):
    hop_invariants = PolynomialKernels.get_implementation(implementation).hop_invariants
    x = make_features(3, cuda_status=True, n_point=3)
    fn = lambda x: hop_invariants(3, 4, x, get_bases(x))
    assert torch.autograd.gradcheck(fn, (x,))
    assert torch.autograd.gradgradcheck(fn, (x,))
