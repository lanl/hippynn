import sys

import pytest
import torch

from hippynn.custom_kernels.polynomials.hop_polynomials import hop_polynomials
from hippynn.custom_kernels.polynomials.polynomials_pytorch import calc_invariants
from hippynn.custom_kernels.registry import PolynomialKernels
from hippynn.layers.hiplayers.interactions import _invariant_counts
from hippynn.layers.hiplayers.tensors import TensorExtractor, cartesian_irreducible_mapping, cmaps

POLYNOMIAL_KERNELS_AVAILABLE = PolynomialKernels.get_available_implementations()
# The pytorch implementation is the reference, so it is not tested against itself.
TEST_KERNELS = list(set(POLYNOMIAL_KERNELS_AVAILABLE + ["triton", "triton_parallel", "triton_codegen", "numba"]) - {"pytorch"})

KERNEL_PARAMETRIZATION = []
for kname in TEST_KERNELS:
    skip = kname not in POLYNOMIAL_KERNELS_AVAILABLE
    marks = pytest.mark.skipif(skip, reason=f"hop_invariants implementation {kname!r} not available")
    KERNEL_PARAMETRIZATION.append(pytest.param(kname, marks=marks))

LAYER_ORDERS = [(l_max, n_max) for l_max in range(4) for n_max in range(1, 5)]
POLYNOMIAL_ORDERS = [*LAYER_ORDERS, (3, 5), (4, 7)]
TOLERANCES = {torch.float32: dict(rtol=1e-4, atol=1e-4), torch.float64: {}}


@pytest.fixture
def kernel_at_all_l_max(monkeypatch, implementation):
    """The implementations use pytorch for l_max <= PYTORCH_L_MAX, where it is faster; test the kernel there too."""
    module = sys.modules[PolynomialKernels.get_implementation(implementation).hop_invariants.__module__]
    monkeypatch.setattr(module, "PYTORCH_L_MAX", -1)


def device_for(implementation):
    # Each implementation defers to pytorch on the devices it does not support, so it is only tested on its own.
    return torch.device("cpu" if implementation in ("numba", "pytorch") else "cuda")


def make_features(l_max, implementation, dtype=torch.float64):
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(3, (l_max + 1) ** 2, generator=gen, dtype=dtype)
    return x.to(device_for(implementation)).requires_grad_(True)


@pytest.mark.parametrize("implementation", KERNEL_PARAMETRIZATION)
@pytest.mark.parametrize("l_max,n_max", POLYNOMIAL_ORDERS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
def test_hop_invariants(implementation, l_max, n_max, dtype, kernel_at_all_l_max):
    if n_max > 4 and implementation in ("triton", "triton_parallel"):
        pytest.skip("Avoid autotuning large polynomial tables; numba exercises the same tables.")
    hop_invariants = PolynomialKernels.get_implementation(implementation).hop_invariants
    x = make_features(l_max, implementation, dtype)
    if n_max > 4:
        x = x * 0.2  # Keep high powers small in single precision.
    C = [c.to(x.device, x.dtype) for c in cmaps.values()]
    if l_max == 4:
        C.append(cartesian_irreducible_mapping(4).to(x.device, x.dtype))
    result = hop_invariants(l_max, n_max, x, C)
    expected = calc_invariants(l_max, n_max, x, C)
    torch.testing.assert_close(result, expected, **TOLERANCES[dtype])
    if dtype != torch.float64:
        return  # gradcheck needs float64.
    if n_max <= 4:
        fn = lambda x: hop_invariants(l_max, n_max, x, C)
        assert torch.autograd.gradcheck(fn, (x,))
        assert torch.autograd.gradgradcheck(fn, (x,))
        return

    # For higher orders compare directly with Cartesian autograd instead of finite differences.
    g = torch.randn_like(result, requires_grad=True)
    h = torch.randn_like(x)
    (dx,) = torch.autograd.grad(result, x, g, create_graph=True)
    (ref_dx,) = torch.autograd.grad(expected, x, g, create_graph=True)
    torch.testing.assert_close(dx, ref_dx)
    torch.testing.assert_close(torch.autograd.grad(dx, (x, g), h), torch.autograd.grad(ref_dx, (x, g), h))


@pytest.mark.skipif("numba" not in POLYNOMIAL_KERNELS_AVAILABLE, reason="Requires numba")
def test_compiled_polynomials():
    """Same input and output shapes, but different polynomials and derivatives."""
    from hippynn.custom_kernels.polynomials.autograd_wrapper import PolynomialLevels
    from hippynn.custom_kernels.polynomials.polynomials_numba import evaluate_polynomials

    evaluate = torch.compile(evaluate_polynomials, fullgraph=True, dynamic=True, backend="aot_eager")
    x = torch.randn(5, 2, requires_grad=True)
    for c in (2.0, -3.0):
        table = torch.tensor([1.0, c]), torch.tensor([[0, 1], [1, 1]]), torch.tensor([2]), 2
        polynomials = PolynomialLevels(table, n_outputs=1)
        result = evaluate(x, polynomials)
        a, b = x.unbind(dim=1)
        expected = (a * b + c * b.square()).unsqueeze(1)
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(torch.autograd.grad(result.sum(), x), torch.autograd.grad(expected.sum(), x))


@pytest.mark.parametrize("l_max,n_max", LAYER_ORDERS)
def test_invariant_counts(l_max, n_max):
    """The invariants computed match the counts the HIP-HOP interaction layer is sized by."""
    x = torch.randn(3, (l_max + 1) ** 2)
    C = list(cmaps.values())
    _, _, sizes, _ = hop_polynomials(l_max, n_max, dict(enumerate(C)))
    assert len(sizes) == calc_invariants(l_max, n_max, x, C).shape[1] == _invariant_counts[n_max, l_max]


@pytest.mark.parametrize("implementation", [pytest.param("pytorch"), *KERNEL_PARAMETRIZATION])
def test_hop_invariants_rotation(implementation):
    """The invariants at l_max=3 do not change when the directions they are computed from are rotated."""
    gen = torch.Generator().manual_seed(0)
    rhats = torch.nn.functional.normalize(torch.randn(11, 3, generator=gen, dtype=torch.float64), dim=1)
    rotation, _ = torch.linalg.qr(torch.randn(3, 3, generator=gen, dtype=torch.float64))
    if torch.linalg.det(rotation) < 0:
        rotation = -rotation  # Make it proper; in 3D this flips the sign of the determinant.

    device = device_for(implementation)
    extractor = TensorExtractor(l_max=3).to(torch.float64)
    features = lambda r: torch.cat(extractor(r), dim=1).to(device)
    C = [c.to(device, torch.float64) for c in cmaps.values()]
    hop_invariants = PolynomialKernels.get_implementation(implementation).hop_invariants
    invariants, rotated = (hop_invariants(3, 4, features(r), C) for r in (rhats, rhats @ rotation))
    # The projections in TensorExtractor are computed in float32, so the features are only accurate to float32.
    torch.testing.assert_close(rotated, invariants, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("implementation", [pytest.param("pytorch"), *KERNEL_PARAMETRIZATION])
@pytest.mark.parametrize("l_max,n_max,n_invariants", [(0, 2, 1), (1, 1, 1), (1, 2, 2)])
def test_hop_invariants_single_point(implementation, l_max, n_max, n_invariants):
    """One point keeps its batch dimension, including where the implementations use pytorch."""
    x = make_features(l_max, implementation)[:1].detach()
    C = [c.to(x.device, x.dtype) for c in cmaps.values()]
    invariants = PolynomialKernels.get_implementation(implementation).hop_invariants(l_max, n_max, x, C)
    expected = torch.stack([x[:, 0], (x[:, 1:4] ** 2).sum(dim=1)][:n_invariants], dim=1)
    assert invariants.shape == (1, n_invariants)
    torch.testing.assert_close(invariants, expected)
