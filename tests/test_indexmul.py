"""Indexed bilinear contractions and the two orders of the interaction sum."""

from unittest.mock import patch

import pytest
import torch

from hippynn import custom_kernels, settings
from hippynn.custom_kernels import interaction_sums
from hippynn.custom_kernels.registry import IndexMulKernels, TensorMessagePassingKernels
from hippynn.layers.hiplayers.interactions import HOPInteractionLayer, InteractLayer
from hippynn.layers.hiplayers.sensitivity import GaussianSensitivityModule
from hippynn.layers.hiplayers.tensors import TensorExtractor


@pytest.mark.parametrize("implementation", IndexMulKernels.get_available_implementations())
@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
@pytest.mark.parametrize("empty", [False, True])
def test_indexmul(implementation, device, empty):
    # Exercise each implementation's device fallback through double backward too.
    indexmul = IndexMulKernels.get_implementation(implementation).indexmul
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(3, 2, 2, 3, generator=gen, dtype=torch.float64).to(device).requires_grad_()
    z = torch.randn(2, 3, 2, 3, generator=gen, dtype=torch.float64).to(device).requires_grad_()
    # Repeated pairs and both interior and trailing empty output rows.
    alpha, beta, gamma = torch.tensor([[0, 2, 1, 0], [1, 0, 1, 1], [2, 0, 0, 2]], device=device)[:, : 0 if empty else 4]
    result = indexmul(x, z, alpha, beta, gamma, 4)
    expected = torch.einsum("puck,pvck->puvc", x[alpha], z[beta])
    torch.testing.assert_close(result, x.new_zeros(4, 2, 3, 2).index_add_(0, gamma, expected))
    fn = lambda a, b: indexmul(a, b, alpha, beta, gamma, 4)
    assert torch.autograd.gradcheck(fn, (x, z), fast_mode=True)
    assert torch.autograd.gradgradcheck(fn, (x, z), fast_mode=True)


@pytest.mark.skipif("triton" not in IndexMulKernels.get_available_implementations(), reason="Triton indexmul unavailable")
@pytest.mark.parametrize("u,v,c,k", [(17, 11, 13, 37), (11, 37, 17, 13), (13, 11, 17, 131)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
def test_triton_indexmul_shapes(kernel_settings, u, v, c, k, dtype):
    """Check partial tiles in the forward calculation and both input gradients."""
    kernel_settings.TRITON_AUTOTUNE = "off"
    custom_kernels.clear_caches()
    indexmul = IndexMulKernels.get_implementation("triton").indexmul
    # Small integers keep the sums exact regardless of reduction order.
    gen = torch.Generator().manual_seed(0)
    x = torch.randint(-1, 2, (3, u, c, k), generator=gen).to("cuda", dtype).requires_grad_()
    z = torch.randint(-1, 2, (2, v, c, k), generator=gen).to("cuda", dtype).requires_grad_()
    # Use distinct primes for all independent axes so a misplaced axis can't broadcast.
    alpha, beta, gamma = torch.tensor(
        [[0, 2, 1, 0, 2, 1, 0], [1, 0, 1, 1, 1, 0, 0], [2, 0, 0, 2, 3, 2, 0]], device="cuda", dtype=torch.int32
    )
    result = indexmul(x, z, alpha, beta, gamma, 5)
    pairs = torch.einsum("puck,pvck->puvc", x[alpha], z[beta])
    expected = x.new_zeros(5, u, v, c).index_add_(0, gamma, pairs)
    torch.testing.assert_close(result, expected)
    # Summing supplies an expanded (zero-stride) gradient to indexmul.
    torch.testing.assert_close(torch.autograd.grad(result.sum(), (x, z)), torch.autograd.grad(expected.sum(), (x, z)))


def test_sparse_indexmul_repeated_pair():
    """All pairs can reduce to a single sparse entry, even with multiple output features."""
    indexmul = IndexMulKernels.get_implementation("sparse").indexmul
    x = torch.randn(3, 2, 1, 1)
    z = torch.randn(1, 4, 1, 1)
    atom = torch.zeros(3, dtype=torch.int32)
    with torch.sparse.check_sparse_tensor_invariants():
        result = indexmul(x, z, None, atom, atom, 1)
    torch.testing.assert_close(result[0, :, :, 0], torch.outer(x.sum(0).flatten(), z.flatten()))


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


@pytest.mark.parametrize("implementation", IndexMulKernels.get_available_implementations())
@pytest.mark.parametrize("angular", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_interaction_sum_gradients(kernel_settings, implementation, angular, empty):
    kernel_settings.USE_INDEXMUL_KERNELS = implementation
    custom_kernels.set_custom_kernels("pytorch")
    device = "cuda" if implementation == "triton" else "cpu"
    gen = torch.Generator().manual_seed(0)
    p = 0 if empty else 4
    i, j = torch.tensor([[0, 2, 0, 2], [2, 1, 2, 0]], device=device)[:, :p]
    shapes = [(p, 2), (4, 3), (2, 5, 3)]
    if angular:
        shapes.append((p, 3))
    inputs = [torch.randn(shape, generator=gen, dtype=torch.float64).to(device).requires_grad_() for shape in shapes]

    def evaluate(schedule):
        y = schedule(*inputs[:3], i, j, *inputs[3:])
        gradients = torch.autograd.grad(y.square().sum(), inputs, create_graph=True)
        force_grads = torch.autograd.grad(gradients[0].square().sum(), inputs)
        return y, gradients, force_grads

    expected = evaluate(interaction_sums.postmix)
    if not angular:
        # Scalar premix uses the selected featsum, unlike the pair messages in HIP-HOP-NN.
        kernel_settings.USE_ENV_KERNELS = "indexmul"
        custom_kernels.set_custom_kernels("pytorch")
    torch.testing.assert_close(evaluate(interaction_sums.premix), expected)


def test_indexmul_pytorch_selection(kernel_settings):
    """With only pytorch installed, auto uses sparse but we can still request dense."""
    with patch.object(custom_kernels, "CUSTOM_KERNELS_AVAILABLE", ["pytorch"]):
        assert IndexMulKernels.select_implementation("auto") is IndexMulKernels.get_implementation("sparse")
        assert IndexMulKernels.select_implementation("pytorch") is IndexMulKernels.get_implementation("pytorch")


def test_tensor_envsum_selection(kernel_settings):
    """Automatic selection prefers triton indexmul without changing the ordinary envsum."""
    kernel_settings.USE_TENSOR_ENV_KERNELS = "auto"
    custom_kernels.set_custom_kernels("pytorch")
    assert custom_kernels.tensor_envsum is TensorMessagePassingKernels.get_implementation("envsum").tensor_envsum
    envsum = custom_kernels.envsum
    custom_kernels.set_custom_kernels("auto")
    if "triton" in IndexMulKernels.get_available_implementations():
        assert custom_kernels.tensor_envsum is TensorMessagePassingKernels.get_implementation("triton_indexmul").tensor_envsum
    assert custom_kernels.envsum is envsum


@pytest.mark.parametrize("order", ["postmix", "premix"])
@pytest.mark.parametrize("angular", [False, True])
def test_compiled_interaction_sum(kernel_settings, order, angular):
    """A fixed schedule can use the same compiled graph for different batch sizes."""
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


def test_interaction_sum_fallback(kernel_settings):
    """Only timing can switch orders on OOM. The selected order runs with gradients enabled."""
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
    # Restoring envsum doesn't change the cached order. An OOM in premix must propagate.
    with patch.object(custom_kernels, "featsum", side_effect=torch.OutOfMemoryError()):
        with pytest.raises(torch.OutOfMemoryError):
            custom_kernels.interaction_sum(*args)
        # Clearing the caches lets us choose postmix for the same inputs.
        kernel_settings.INTERACTION_SCHEDULE = "postmix"
        custom_kernels.clear_caches()
        torch.testing.assert_close(custom_kernels.interaction_sum(*args), expected)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), weights), torch.autograd.grad(expected.sum(), weights))


@pytest.mark.parametrize("hop", [False, True])
def test_force_training_across_mixing_orders(kernel_settings, hop):
    """Changing the contraction order should leave force training unchanged."""
    custom_kernels.set_custom_kernels("pytorch")
    args = 3, 5, 2, 0.5, 3.0, 4.0, GaussianSensitivityModule
    if hop:
        layer = HOPInteractionLayer(*args, n_max=4, l_max=3, group_norm=False, group_norm_eps=1e-5)
        extractor = TensorExtractor(l_max=3).double()
    else:
        layer = InteractLayer(*args)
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
        if hop:
            inputs.append(torch.cat(extractor(vectors / distances[:, None]), dim=1))
        output = layer(*inputs)
        energy = output.square().sum()
        (forces,) = torch.autograd.grad(-energy, positions, create_graph=True)
        return output, forces, torch.autograd.grad(forces.square().sum(), parameters)

    expected = evaluate("postmix")
    for order in ("premix", "heuristic", "auto"):
        torch.testing.assert_close(evaluate(order), expected)
