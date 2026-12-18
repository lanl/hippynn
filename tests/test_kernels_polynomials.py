import pytest
import torch

from hippynn.custom_kernels import polynomials
from hippynn.custom_kernels.polynomials.hop_polynomials import hop_polynomials
from hippynn.custom_kernels.polynomials.polynomials_pytorch import calc_invariants
from hippynn.custom_kernels.registry import PolynomialKernels
from hippynn.layers.hiplayers.interactions import _invariant_counts
from hippynn.layers.hiplayers.tensors import TensorExtractor, cmaps

POLYNOMIAL_KERNELS_AVAILABLE = PolynomialKernels.get_available_implementations()
# The pytorch implementation is the reference, so it is not tested against itself.
TEST_KERNELS = list(set(POLYNOMIAL_KERNELS_AVAILABLE + ["triton", "triton_parallel", "triton_codegen", "mps", "numba"]) - {"pytorch"})

LAYER_ORDERS = [(l_max, n_max) for l_max in range(4) for n_max in range(1, 5)]
TOLERANCES = {torch.float32: dict(rtol=1e-4, atol=1e-4), torch.float64: {}}


def kernel_case(name, *args, slow=False):
    marks = []
    if name not in POLYNOMIAL_KERNELS_AVAILABLE:
        marks.append(pytest.mark.skip(reason=f"hop_invariants implementation {name!r} not available"))
    if slow:
        marks.append(pytest.mark.slow)
    return pytest.param(*args, name, marks=marks)


# Slow (l_max, n_max) cases include first-use costs and, for float64, derivative checks.
SLOW_ORDERS = {
    ("numba", torch.float32): {(0, 1)},
    ("numba", torch.float64): {(0, 1)},
    ("triton", torch.float32): {(2, 3), (2, 4), (3, 3), (3, 4)},
    ("triton", torch.float64): {(0, 1), (1, 1), (1, 2), (2, 1), (2, 2), (2, 3), (2, 4), (3, 1), (3, 2), (3, 3), (3, 4)},
    ("triton_parallel", torch.float64): {(1, 2), (2, 1), (2, 2), (2, 3), (2, 4), (3, 2), (3, 3), (3, 4)},
    ("triton_codegen", torch.float64): {(1, 1)},
}
INVARIANT_CASES = [
    kernel_case(name, dtype, l_max, n_max, slow=(l_max, n_max) in SLOW_ORDERS.get((name, dtype), ()))
    for dtype in (torch.float32, torch.float64)
    for l_max, n_max in LAYER_ORDERS
    for name in TEST_KERNELS
    if not (name == "mps" and dtype == torch.float64)  # Metal has no double precision.
]


@pytest.fixture
def kernel_at_all_l_max(monkeypatch):
    # Add this fixture to a test signature
    # in order to run the kernels even for l_max = 0 or 1,
    # where we normally use pytorch because it is faster.
    monkeypatch.setattr(polynomials, "PYTORCH_L_MAX", -1)


def device_for_implementation(implementation):
    # Each implementation defers to pytorch on the devices it does not support, so it is only tested on its own.
    if implementation in ("numba", "pytorch"):
        return torch.device("cpu")
    return torch.device("mps" if implementation == "mps" else "cuda")


def make_features(l_max, implementation, dtype=torch.float64):
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(3, (l_max + 1) ** 2, generator=gen, dtype=dtype)
    return x.to(device_for_implementation(implementation)).requires_grad_(True)


def derivatives(hop_invariants, l_max, n_max, x, C):
    """The invariants and their first and second derivatives, contracted with fixed weights."""
    result = hop_invariants(l_max, n_max, x, C)
    weights = torch.linspace(-1, 1, result.numel(), dtype=x.dtype).view_as(result).to(x.device)
    (grad,) = torch.autograd.grad((result * weights).sum(), x, create_graph=True)
    # Gradients of linear invariants (l_max=0) may be constant.
    second = torch.autograd.grad(grad.square().sum(), x)[0] if grad.requires_grad else torch.zeros_like(x)
    return result, grad, second


@pytest.mark.parametrize("dtype,l_max,n_max,implementation", INVARIANT_CASES, ids=str)
def test_hop_invariants(implementation, l_max, n_max, dtype, kernel_at_all_l_max):
    hop_invariants = PolynomialKernels.get_implementation(implementation).hop_invariants
    x = make_features(l_max, implementation, dtype)
    C = [c.to(x.device, x.dtype) for c in cmaps.values()]
    result = hop_invariants(l_max, n_max, x, C)
    expected = calc_invariants(l_max, n_max, x, C)
    torch.testing.assert_close(result, expected, **TOLERANCES[dtype])
    if dtype == torch.float64:
        fn = lambda x: hop_invariants(l_max, n_max, x, C)
        assert torch.autograd.gradcheck(fn, (x,))
        assert torch.autograd.gradgradcheck(fn, (x,))
    else:
        # gradcheck needs double precision, so compare the derivatives with pytorch instead.
        actual = derivatives(hop_invariants, l_max, n_max, x, C)
        torch.testing.assert_close(actual, derivatives(calc_invariants, l_max, n_max, x, C), **TOLERANCES[dtype])


@pytest.mark.slow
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


@pytest.mark.parametrize("implementation", [kernel_case(name, slow=name == "triton") for name in ["pytorch", *TEST_KERNELS]])
def test_hop_invariants_rotation(implementation):
    """The invariants at l_max=3 do not change when the directions they are computed from are rotated."""
    gen = torch.Generator().manual_seed(0)
    rhats = torch.nn.functional.normalize(torch.randn(11, 3, generator=gen, dtype=torch.float64), dim=1)
    rotation, _ = torch.linalg.qr(torch.randn(3, 3, generator=gen, dtype=torch.float64))
    if torch.linalg.det(rotation) < 0:
        rotation = -rotation  # Make it proper; in 3D this flips the sign of the determinant.

    device = device_for_implementation(implementation)
    dtype = torch.float32 if device.type == "mps" else torch.float64
    extractor = TensorExtractor(l_max=3).to(torch.float64)
    features = lambda r: torch.cat(extractor(r), dim=1).to(device, dtype)
    C = [c.to(device, dtype) for c in cmaps.values()]
    hop_invariants = PolynomialKernels.get_implementation(implementation).hop_invariants
    invariants, rotated = (hop_invariants(3, 4, features(r), C) for r in (rhats, rhats @ rotation))
    # The projections in TensorExtractor are computed in float32, so the features are only accurate to float32.
    torch.testing.assert_close(rotated, invariants, rtol=1e-5, atol=1e-5)
