"""Indexed bilinear contractions and the two orders of the interaction sum."""

import contextlib
import itertools
from unittest.mock import patch

import pytest
import torch

from hippynn import custom_kernels, settings
from hippynn.custom_kernels import interaction_sums
from hippynn.custom_kernels.registry import IndexMulKernels
from hippynn.layers.hiplayers.interactions import HOPInteractionLayer, InteractLayer, InteractLayerQuad, InteractLayerVec
from hippynn.layers.hiplayers.sensitivity import GaussianSensitivityModule
from hippynn.layers.hiplayers.tensors import TensorExtractor

INDEXMUL_DEVICES = ["cpu"]
if torch.cuda.is_available():
    INDEXMUL_DEVICES.append("cuda")
if torch.backends.mps.is_available():
    INDEXMUL_DEVICES.append("mps")


@pytest.mark.parametrize("implementation", IndexMulKernels.get_available_implementations())
@pytest.mark.parametrize("device", INDEXMUL_DEVICES)
@pytest.mark.parametrize("empty", [False, True])
def test_indexmul(implementation, device, empty):
    # Exercise each implementation's device fallback through double backward too.
    indexmul = IndexMulKernels.get_implementation(implementation).indexmul
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(3, 2, 2, 3, generator=gen, dtype=torch.float64)
    z = torch.randn(2, 3, 2, 3, generator=gen, dtype=torch.float64)
    # Repeated pairs and both interior and trailing empty output rows.
    indices = torch.tensor([[0, 2, 1, 0], [1, 0, 1, 1], [2, 0, 0, 2]])[:, : 0 if empty else 4]

    if device == "mps":
        # Metal has no double precision, so compare with the CPU instead of using gradcheck.
        def derivatives(device):
            a, b = (t.to(device, torch.float32).requires_grad_() for t in (x, z))
            alpha, beta, gamma = indices.to(device)
            result = indexmul(a, b, alpha, beta, gamma, 4)
            weights = torch.linspace(-1, 1, result.numel(), device=device).view_as(result)
            grads = torch.autograd.grad((result * weights).sum(), (a, b), create_graph=True)
            second = torch.autograd.grad(sum(g.square().sum() for g in grads), (a, b))
            return [t.cpu() for t in (result, *grads, *second)]

        torch.testing.assert_close(derivatives("mps"), derivatives("cpu"))
        return

    x, z = x.to(device).requires_grad_(), z.to(device).requires_grad_()
    alpha, beta, gamma = indices.to(device)
    expected = torch.einsum("puck,pvck->puvc", x[alpha], z[beta])
    fn = lambda a, b: indexmul(a, b, alpha, beta, gamma, 4)
    with torch.sparse.check_sparse_tensor_invariants():
        torch.testing.assert_close(fn(x, z), x.new_zeros(4, 2, 3, 2).index_add_(0, gamma, expected))
        assert torch.autograd.gradcheck(fn, (x, z), fast_mode=True)
        assert torch.autograd.gradgradcheck(fn, (x, z), fast_mode=True)


# Check every mps kernel, since the choice between them depends on the sizes.
MPS_KERNEL_CHOICES = [*(("split_k", s) for s in (2, 4, 8, 16, 32)), *(("lanes", bu) for bu in (1, 2, 4, 8, 16))]

SHAPE_CASES = []
for backend, dtypes, choices in (
    ("triton", (torch.float32, torch.float64), [None]),
    ("mps", (torch.float32, torch.float16, torch.bfloat16), MPS_KERNEL_CHOICES),
):
    skip = backend not in IndexMulKernels.get_available_implementations()
    marks = pytest.mark.skipif(skip, reason=f"{backend} indexmul unavailable")
    for dtype, choice in itertools.product(dtypes, choices):
        name = backend if choice is None else "{}-{}-{}".format(backend, *choice)
        SHAPE_CASES.append(pytest.param(backend, dtype, choice, marks=marks, id=f"{name}-{dtype}"))


@pytest.mark.parametrize("k", [1, 20, 64, 100, 512])
@pytest.mark.parametrize("u,w", [(1, 1), (5, 1), (1, 20), (100, 1), (20, 80), (320, 512)])
@pytest.mark.parametrize("contiguous", [True, False])
def test_mps_kernel_choice(u, w, k, contiguous):
    """The mps kernel is chosen from those we compile, for any sizes and layout."""
    from hippynn.custom_kernels.indexed_bilinear import indexmul_mps

    x = torch.empty(2, u, 1, k)
    # As in featsum, k need not vary fastest.
    z = torch.empty(2, w, 1, k) if contiguous else torch.empty(2, k, 1, w).transpose(1, 3)
    assert indexmul_mps._choose_kernel(x, z, u, w) in MPS_KERNEL_CHOICES


@pytest.mark.parametrize("u,v,c,k", [(17, 11, 13, 37), (11, 37, 17, 13), (13, 11, 17, 131)])
@pytest.mark.parametrize("owner", ["atom", "pair"])
@pytest.mark.parametrize("backend,dtype,choice", SHAPE_CASES)
def test_indexmul_shapes(kernel_settings, u, v, c, k, owner, backend, dtype, choice):
    """Check partial tiles in the forward calculation and both input gradients."""
    if backend == "triton":
        kernel_settings.TRITON_AUTOTUNE = "off"
        custom_kernels.clear_caches()
        device, launches = "cuda", contextlib.nullcontext()
    else:
        from hippynn.custom_kernels.indexed_bilinear import indexmul_mps

        # Use a number of rows per launch that does not divide the output.
        device, launches = "mps", patch.multiple(indexmul_mps, _MAX_ROWS=2, _choose_kernel=lambda *args: choice)
    indexmul = IndexMulKernels.get_implementation(backend).indexmul
    # Small integers keep the sums exact regardless of reduction order.
    gen = torch.Generator().manual_seed(0)
    x = torch.randint(-1, 2, (3, u, c, k), generator=gen).to(device, dtype).requires_grad_()
    z = torch.randint(-1, 2, (2, v, c, k), generator=gen).to(device, dtype).requires_grad_()
    # Use distinct primes for all independent axes so a misplaced axis can't broadcast.
    alpha, beta, gamma = torch.tensor(
        [[0, 2, 1, 0, 2, 1, 0], [1, 0, 1, 1, 1, 0, 0], [2, 0, 0, 2, 3, 2, 0]], device=device, dtype=torch.int32
    )
    output_size = 5
    if owner == "pair":
        gamma = output_size = None
    with launches:
        result = indexmul(x, z, alpha, beta, gamma, output_size)
        # Summing supplies an expanded (zero-stride) gradient to indexmul.
        grads = torch.autograd.grad(result.sum(), (x, z))
    # Compute the reference in double precision on the CPU, since mps supports neither.
    xx, zz = (t.detach().cpu().double().requires_grad_() for t in (x, z))
    pairs = torch.einsum("puck,pvck->puvc", xx[alpha.cpu()], zz[beta.cpu()])
    expected = pairs if gamma is None else xx.new_zeros(5, u, v, c).index_add_(0, gamma.cpu(), pairs)
    expected_grads = torch.autograd.grad(expected.sum(), (xx, zz))
    torch.testing.assert_close(result.cpu(), expected.to(dtype))
    torch.testing.assert_close([g.cpu() for g in grads], [g.to(dtype) for g in expected_grads])


@pytest.fixture
def kernel_settings():
    env, tensor_env = settings.USE_ENV_KERNELS, settings.USE_TENSOR_ENV_KERNELS
    indexmul, polynomial = settings.USE_INDEXMUL_KERNELS, settings.USE_POLYNOMIAL_KERNELS
    schedule, autotune = settings.INTERACTION_SCHEDULE, settings.TRITON_AUTOTUNE
    # Use the uncompiled PyTorch reference for postmix, including the envsum inside tensor_envsum.
    settings.USE_ENV_KERNELS = "_pytorch_raw"
    settings.USE_TENSOR_ENV_KERNELS = "envsum"
    settings.USE_INDEXMUL_KERNELS = settings.USE_POLYNOMIAL_KERNELS = "auto"
    yield settings
    settings.USE_ENV_KERNELS, settings.USE_TENSOR_ENV_KERNELS = env, tensor_env
    settings.USE_INDEXMUL_KERNELS, settings.USE_POLYNOMIAL_KERNELS = indexmul, polynomial
    settings.INTERACTION_SCHEDULE, settings.TRITON_AUTOTUNE = schedule, autotune
    custom_kernels.clear_caches()
    # Restore automatic selection as well as any per-family overrides.
    custom_kernels.set_custom_kernels(settings.USE_CUSTOM_KERNELS)


@pytest.mark.parametrize("order", ["postmix", "premix", "heuristic", "auto"])
@pytest.mark.parametrize("angular", [False, True])
def test_compiled_interaction_sum(kernel_settings, order, angular):
    """Every schedule can use the same compiled graph for different batch sizes."""
    kernel_settings.INTERACTION_SCHEDULE = order
    kernel_settings.USE_INDEXMUL_KERNELS = "sparse"  # Exercise the indexmul custom op in angular premix.
    custom_kernels.set_custom_kernels("pytorch")
    compiled = torch.compile(custom_kernels.interaction_sum, fullgraph=True, dynamic=True, backend="aot_eager")
    weights = torch.randn(2, 5, 3, dtype=torch.float64)

    def check(n_atoms):
        atoms = torch.arange(n_atoms)
        i = atoms.repeat(2)
        j = torch.cat([atoms.roll(1), atoms.roll(-1)])
        tensors = torch.randn(len(i), 4, dtype=torch.float64) if angular else None
        args = torch.randn(len(i), 2, dtype=torch.float64), torch.randn(n_atoms, 3, dtype=torch.float64), weights, i, j, tensors
        torch.testing.assert_close(compiled(*args), interaction_sums.postmix(*args))

    check(40)
    with torch.compiler.set_stance("fail_on_recompile"):
        check(41)


def test_angular_premix_autocast(kernel_settings):
    """Autocast can change the dtype of the matrix product alone."""
    kernel_settings.USE_INDEXMUL_KERNELS = "sparse"
    custom_kernels.set_custom_kernels("pytorch")
    i, j = torch.tensor([[0, 0, 1], [1, 2, 0]])
    weights = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    args = torch.ones(3, 2), torch.eye(3), weights, i, j, torch.ones(3, 4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = interaction_sums.premix(*args)
    torch.testing.assert_close(actual, interaction_sums.postmix(*args))


def test_interaction_sum_fallback(kernel_settings):
    """If postmix runs out of memory during timing, premix gives the same values and gradients."""
    kernel_settings.INTERACTION_SCHEDULE = "auto"
    custom_kernels.set_custom_kernels("pytorch")
    custom_kernels.clear_caches()
    i, j = torch.tensor([[0, 1, 0], [1, 2, 1]])
    weights = torch.randn(2, 3, 5, requires_grad=True)
    args = torch.randn(3, 2), torch.randn(4, 5), weights, i, j
    expected = interaction_sums.postmix(*args)
    with patch.object(custom_kernels, "envsum", side_effect=torch.OutOfMemoryError()):
        with pytest.warns(RuntimeWarning, match="postmix"):
            actual = custom_kernels.interaction_sum(*args)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), weights), torch.autograd.grad(expected.sum(), weights))


@pytest.mark.parametrize("layer_class", [InteractLayer, InteractLayerVec, InteractLayerQuad, HOPInteractionLayer])
def test_force_training_across_mixing_orders(kernel_settings, layer_class):
    """Changing the contraction order should leave force training unchanged."""
    custom_kernels.set_custom_kernels("pytorch")
    args = 3, 5, 2, 0.5, 3.0, 4.0, GaussianSensitivityModule
    if layer_class is HOPInteractionLayer:
        layer = HOPInteractionLayer(*args, n_max=4, l_max=3, group_norm=False, group_norm_eps=1e-5)
        extractor = TensorExtractor(l_max=3).double()
    elif layer_class is InteractLayer:
        layer = InteractLayer(*args)
    else:
        layer = layer_class(*args, cusp_reg=1e-6)
    layer.double()
    parameters = [p for p in layer.parameters() if p.requires_grad]
    features = torch.randn(4, 3, dtype=torch.float64)
    positions = torch.tensor([[0, 0, 0], [1.1, 0, 0], [0, 1.4, 0], [0, 0, 1.2]], dtype=torch.float64, requires_grad=True)
    i, j = torch.where(~torch.eye(4, dtype=torch.bool))

    def evaluate(order):
        kernel_settings.INTERACTION_SCHEDULE = order
        custom_kernels.clear_caches()
        vectors = positions[j] - positions[i]
        distances = vectors.norm(dim=1)
        inputs = [features, i, j, distances]
        if layer_class is HOPInteractionLayer:
            inputs.append(torch.cat(extractor(vectors / distances[:, None]), dim=1))
        elif layer_class is not InteractLayer:
            inputs.append(vectors)
        output = layer(*inputs)
        energy = output.square().sum()
        (forces,) = torch.autograd.grad(-energy, positions, create_graph=True)
        return output, forces, torch.autograd.grad(forces.square().sum(), parameters)

    expected = evaluate("postmix")
    for order in ("premix", "heuristic", "auto"):
        torch.testing.assert_close(evaluate(order), expected)


@pytest.mark.parametrize("layer_class", [InteractLayerVec, InteractLayerQuad])
@pytest.mark.parametrize("cusp_reg", [1e-30, 1e-6])
def test_deprecated_cusp_reg_keeps_postmix(kernel_settings, layer_class, cusp_reg):
    """Layers from before cusp_reg was a parameter use premix only if we ask for it."""
    custom_kernels.set_custom_kernels("pytorch")
    # With many input features and few output features, the estimate favors premix.
    layer = layer_class(40, 2, 2, 0.5, 3.0, 4.0, GaussianSensitivityModule, cusp_reg=cusp_reg)
    vectors = torch.tensor([[1.1, 0, 0], [-1.1, 0, 0]])
    args = torch.randn(2, 40), torch.tensor([0, 1]), torch.tensor([1, 0]), vectors.norm(dim=1), vectors
    for order in ("postmix", "heuristic", "premix"):
        kernel_settings.INTERACTION_SCHEDULE = order
        custom_kernels.clear_caches()
        with patch.object(interaction_sums, "premix", wraps=interaction_sums.premix) as premix:
            layer(*args)
        assert premix.called == (order == "premix" or (order == "heuristic" and cusp_reg > 1e-30))
