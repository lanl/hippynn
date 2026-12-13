import math
import sys

import pytest
import torch

from hippynn.custom_kernels import clear_polynomial_cache
from hippynn.custom_kernels.polynomials.autograd_wrapper import get_polynomial_levels, wrap_polynomials
from hippynn.custom_kernels.polynomials.fused_polynomials import fused_polynomials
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

LN_MAX = [(l_max, n_max) for l_max in range(4) for n_max in range(1, 5)]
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


def test_polynomial_cache():
    x = make_features(2, "pytorch")
    C = [c.to(x.dtype) for c in cmaps.values()]
    levels = get_polynomial_levels(2, 3, x, C)
    # Another layer with its own copy of the basis should reuse all derivative levels too.
    assert get_polynomial_levels(2, 3, x[:1], [c.clone() for c in C]) is levels
    assert get_polynomial_levels(2, 3, x.float(), [c.float() for c in C]) is not levels
    clear_polynomial_cache()
    assert get_polynomial_levels(2, 3, x, C) is not levels


@pytest.mark.parametrize("implementation", KERNEL_PARAMETRIZATION)
@pytest.mark.parametrize("l_max,n_max", LN_MAX)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
def test_hop_invariants(implementation, l_max, n_max, dtype, kernel_at_all_l_max):
    hop_invariants = PolynomialKernels.get_implementation(implementation).hop_invariants
    x = make_features(l_max, implementation, dtype)
    C = [c.to(x.device, x.dtype) for c in cmaps.values()]
    torch.testing.assert_close(hop_invariants(l_max, n_max, x, C), calc_invariants(l_max, n_max, x, C), **TOLERANCES[dtype])
    if dtype != torch.float64:
        return  # gradcheck needs float64.
    fn = lambda x: hop_invariants(l_max, n_max, x, C)
    assert torch.autograd.gradcheck(fn, (x,))
    assert torch.autograd.gradgradcheck(fn, (x,))


@pytest.mark.parametrize("l_max,n_max", LN_MAX)
def test_invariant_counts(l_max, n_max):
    """The invariants computed match the counts the HIP-HOP interaction layer is sized by."""
    x = torch.randn(3, (l_max + 1) ** 2)
    C = list(cmaps.values())
    _, _, sizes, _ = hop_polynomials(l_max, n_max, dict(enumerate(C)))
    assert len(sizes) == calc_invariants(l_max, n_max, x, C).shape[1] == _invariant_counts[n_max, l_max]


@wrap_polynomials
def evaluate_tables(x, coefs, terms, sizes):
    """Exercise the shared autograd wrapper without requiring an optional backend."""
    # The padding index -1 now points to a column of ones.
    padded = torch.cat([x, x.new_ones((len(x), 1))], dim=1)
    monomials = padded[:, terms].prod(-1) * coefs
    return torch.stack([p.sum(1) for p in monomials.split(sizes.tolist(), dim=1)], dim=1)


@pytest.mark.parametrize("l_max,n_max,count", [(3, 5, 14), (4, 3, 11), (4, 4, 20), (4, 5, 21), (4, 7, 22)])
def test_extended_polynomials(l_max, n_max, count):
    """Check the Figure 5 contractions independently of the network's supported orders."""
    x = make_features(l_max, "pytorch") * 0.2
    C = [c.double() for c in cmaps.values()] + [cartesian_irreducible_mapping(4).double()]
    result = evaluate_tables(l_max, n_max, x, C)
    expected = calc_invariants(l_max, n_max, x, C)
    assert result.shape == (len(x), count)
    torch.testing.assert_close(result, expected)

    stages = get_polynomial_levels(l_max, n_max, x, C)
    if n_max < 7:
        assert len(stages) == 1
        return

    # The quartic and seventh-degree contractions reuse the same 15 components.
    intermediate, invariants = stages
    assert len(intermediate[0][2]) == 15
    _, _, sizes, n_input = invariants[0]
    assert n_input == 25 + 15
    assert (sizes[18], sizes[21]) == (18, 435)

    g = torch.randn_like(result, requires_grad=True)
    h = torch.randn_like(x)
    (dx,) = torch.autograd.grad(result, x, g, create_graph=True)
    (ref_dx,) = torch.autograd.grad(expected, x, g, create_graph=True)
    torch.testing.assert_close(dx, ref_dx)
    torch.testing.assert_close(torch.autograd.grad(dx, (x, g), h), torch.autograd.grad(ref_dx, (x, g), h))
    assert len(intermediate) == len(invariants) == 3


@torch.no_grad()
def evaluate_expressions(program, *inputs):
    """Evaluate the generated polynomials in order, without requiring Gluon."""
    variables = list(torch.cat(inputs, dim=1).unbind(1))
    assert len(variables) == program.n_input

    def evaluate(polynomial):
        result = torch.zeros_like(variables[0])
        for term, coef in polynomial.items():
            result += coef * math.prod(variables[i] for i in term)
        return result

    for polynomial in program.intermediates:
        variables.append(evaluate(polynomial))
    return torch.stack([evaluate(p) for p in program.outputs], dim=1)


@pytest.mark.parametrize("l_max,n_max,width,monomials", [(2, 3, 0, 24), (3, 4, 26, 263), (4, 4, 29, 864), (4, 7, 29, 1481)])
def test_fused_polynomials(l_max, n_max, width, monomials):
    x = make_features(l_max, "pytorch") * 0.2
    C = [c.double() for c in cmaps.values()] + [cartesian_irreducible_mapping(4).double()]
    program = fused_polynomials(l_max, n_max, dict(enumerate(C)))
    assert len(program.intermediates) == width
    assert sum(map(len, program.intermediates + program.outputs)) == monomials

    expected = calc_invariants(l_max, n_max, x, C)
    torch.testing.assert_close(evaluate_expressions(program, x), expected)
    g = torch.randn_like(expected, requires_grad=True)
    h = torch.randn_like(x)
    (dx,) = torch.autograd.grad(expected, x, g, create_graph=True)
    backward = program.derivative()
    torch.testing.assert_close(evaluate_expressions(backward, x, g), dx)
    ddx, ddg = torch.autograd.grad(dx, (x, g), h)
    torch.testing.assert_close(evaluate_expressions(backward.derivative(), x, g, h), torch.cat([ddx, ddg], dim=1))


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
