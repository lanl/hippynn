import pytest
import torch

from hippynn.custom_kernels.polynomials.polynomials_pytorch import calc_invariants
from hippynn.custom_kernels.registry import PolynomialKernels
from hippynn.layers.hiplayers.tensors import cmaps

POLYNOMIAL_KERNELS_AVAILABLE = PolynomialKernels.get_available_implementations()
# The pytorch implementation is the reference, so it is not tested against itself.
TEST_KERNELS = list(set(POLYNOMIAL_KERNELS_AVAILABLE + ["triton", "numba"]) - {"pytorch"})

KERNEL_PARAMETRIZATION = []
for kname in TEST_KERNELS:
    skip = kname not in POLYNOMIAL_KERNELS_AVAILABLE
    marks = pytest.mark.skipif(skip, reason=f"hop_invariants implementation {kname!r} not available")
    KERNEL_PARAMETRIZATION.append(pytest.param(kname, marks=marks))

LN_MAX = [(l_max, n_max) for l_max in range(4) for n_max in range(1, 5)]


@pytest.fixture
def kernel_at_all_l_max(monkeypatch, implementation):
    """The implementations use pytorch for l_max <= PYTORCH_L_MAX, where it is faster; test the kernel there too."""
    monkeypatch.setattr(f"hippynn.custom_kernels.polynomials.polynomials_{implementation}.PYTORCH_L_MAX", -1)


def make_features(l_max, implementation):
    # Each implementation defers to pytorch on the devices it does not support, so it is only tested on its own.
    device = torch.device("cpu" if implementation == "numba" else "cuda")
    gen = torch.Generator().manual_seed(0)
    return torch.randn(3, (l_max + 1) ** 2, generator=gen, dtype=torch.float64).to(device).requires_grad_(True)


@pytest.mark.parametrize("implementation", KERNEL_PARAMETRIZATION)
@pytest.mark.parametrize("l_max,n_max", LN_MAX)
def test_hop_invariants(implementation, l_max, n_max, kernel_at_all_l_max):
    hop_invariants = PolynomialKernels.get_implementation(implementation).hop_invariants
    x = make_features(l_max, implementation)
    C = [c.to(x.device, x.dtype) for c in cmaps.values()]
    torch.testing.assert_close(hop_invariants(l_max, n_max, x, C), calc_invariants(l_max, n_max, x, C))
    fn = lambda x: hop_invariants(l_max, n_max, x, C)
    assert torch.autograd.gradcheck(fn, (x,))
    assert torch.autograd.gradgradcheck(fn, (x,))
