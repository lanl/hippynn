"""Indexed bilinear primitives, their environment adapters and interaction schedules."""

from unittest.mock import patch

import pytest
import torch

from hippynn import custom_kernels, settings
from hippynn.custom_kernels import interaction_sums, utils
from hippynn.custom_kernels.env import env_pytorch
from hippynn.custom_kernels.registry import IndexMulKernels, MessagePassingKernels
from hippynn.layers.hiplayers.interactions import HOPInteractionLayer, InteractLayer
from hippynn.layers.hiplayers.sensitivity import GaussianSensitivityModule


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


@pytest.fixture
def kernel_settings():
    active = custom_kernels.CUSTOM_KERNELS_ACTIVE
    env, tensor_env = settings.USE_ENV_KERNELS, settings.USE_TENSOR_ENV_KERNELS
    indexmul, schedule = settings.USE_INDEXMUL_KERNELS, settings.INTERACTION_SCHEDULE
    # Use the uncompiled PyTorch reference for postmix, including the envsum inside tensor_envsum.
    settings.USE_ENV_KERNELS = "_pytorch_raw"
    settings.USE_TENSOR_ENV_KERNELS = "pytorch"
    yield settings
    settings.USE_ENV_KERNELS, settings.USE_TENSOR_ENV_KERNELS = env, tensor_env
    settings.USE_INDEXMUL_KERNELS, settings.INTERACTION_SCHEDULE = indexmul, schedule
    custom_kernels.set_custom_kernels(active)


@pytest.mark.parametrize("implementation", IndexMulKernels.get_available_implementations())
def test_indexmul_env_dispatch(kernel_settings, implementation):
    kernel_settings.USE_ENV_KERNELS = "indexmul"
    kernel_settings.USE_INDEXMUL_KERNELS = implementation
    custom_kernels.set_custom_kernels("pytorch")
    assert custom_kernels.indexmul is IndexMulKernels.get_implementation(implementation).indexmul
    assert custom_kernels.envsum is MessagePassingKernels.get_implementation("indexmul").envsum
    device = "cuda" if implementation == "triton" else "cpu"
    i, j = torch.tensor([[0, 1, 0], [1, 2, 1]], device=device)
    s, z, e = (torch.randn(shape, device=device) for shape in [(3, 2), (4, 5), (4, 2, 5)])
    for name, args in [("envsum", (s, z)), ("sensesum", (e, z)), ("featsum", (e, s))]:
        result = getattr(custom_kernels, name)(*args, i, j)
        torch.testing.assert_close(result, getattr(env_pytorch, name)(*args, i, j))


@pytest.mark.parametrize("implementation", IndexMulKernels.get_available_implementations())
@pytest.mark.parametrize("angular", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_schedule_gradients(kernel_settings, implementation, angular, empty):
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

    torch.testing.assert_close(evaluate(interaction_sums.premix), evaluate(interaction_sums.postmix))


@pytest.mark.skipif("numba" not in IndexMulKernels.get_available_implementations(), reason="Requires CPU kernels with pair sorting")
@pytest.mark.parametrize("schedule", ["postmix", "premix"])
def test_pair_cache_double_backward(kernel_settings, schedule):
    kernel_settings.USE_ENV_KERNELS = kernel_settings.USE_INDEXMUL_KERNELS = "numba"
    kernel_settings.INTERACTION_SCHEDULE = schedule
    custom_kernels.set_custom_kernels("pytorch")
    utils.clear_pair_cache()
    sense, features, weights = [torch.randn(shape, requires_grad=True) for shape in [(4, 2), (4, 3), (2, 5, 3)]]
    i, j = torch.tensor([[0, 2, 0, 2], [2, 1, 2, 0]])

    # Count misses after sorting: spying on the original keys would itself keep their Python objects alive.
    with patch.object(utils, "get_id_and_starts", wraps=utils.get_id_and_starts) as build_rows:
        y = custom_kernels.interaction_sum(sense, features, weights, i, j)
        del i, j
        assert build_rows.call_count == 1  # Only the forward order.
        grad_sense, _ = torch.autograd.grad(y.square().sum(), (sense, features), create_graph=True)
        assert build_rows.call_count == 2  # First use of the reverse order.
        torch.autograd.grad(grad_sense.square().sum(), (features, weights))
        assert build_rows.call_count == 2  # Both orders were reused.


def test_heuristic_schedule(kernel_settings):
    kernel_settings.INTERACTION_SCHEDULE = "heuristic"
    custom_kernels.set_custom_kernels("pytorch")
    i, j = torch.tensor([[0, 1, 0], [1, 2, 1]])
    sense, features = torch.randn(3, 2), torch.randn(4, 3)
    # Scalar schedules have the same matrix product cost. The narrower side wins the pair sum.
    for nf_out, expected in [(2, interaction_sums.premix), (3, interaction_sums.postmix), (5, interaction_sums.postmix)]:
        weights = torch.randn(2, nf_out, 3)
        assert interaction_sums._select_schedule(sense, features, weights, i, j, None) is expected

    # With five outputs, adding angular components reverses the scalar choice.
    weights, angular = torch.randn(2, 5, 3), torch.randn(3, 4)
    args = sense, features, weights, i, j, angular
    assert interaction_sums._select_schedule(*args) is interaction_sums.premix
    torch.testing.assert_close(custom_kernels.interaction_sum(*args), interaction_sums.postmix(*args))
    assert interaction_sums._select_schedule(sense[:0], features, weights, i[:0], j[:0], angular[:0]) is interaction_sums.postmix


def test_auto_schedule(kernel_settings):
    kernel_settings.INTERACTION_SCHEDULE = "auto"
    custom_kernels.set_custom_kernels("pytorch")
    custom_kernels.clear_schedule_cache()
    i, j = torch.tensor([[0, 1, 0], [1, 2, 1]])
    args = torch.randn(3, 2), torch.randn(4, 5), torch.randn(2, 3, 5), i, j
    expected = interaction_sums.postmix(*args)
    for _ in range(2):
        torch.testing.assert_close(custom_kernels.interaction_sum(*args), expected)
        assert len(interaction_sums._schedule_cache) == 1
    kernel_settings.USE_ENV_KERNELS = "indexmul"
    custom_kernels.set_custom_kernels("pytorch")
    torch.testing.assert_close(custom_kernels.interaction_sum(*args), expected)
    assert len(interaction_sums._schedule_cache) == 2
    custom_kernels.clear_schedule_cache()
    assert not interaction_sums._schedule_cache


def test_auto_schedule_fallback(kernel_settings):
    kernel_settings.INTERACTION_SCHEDULE = "auto"
    custom_kernels.set_custom_kernels("pytorch")
    custom_kernels.clear_schedule_cache()
    i, j = torch.tensor([[0, 1, 0], [1, 2, 1]])
    weights = torch.randn(2, 3, 5, requires_grad=True)
    args = torch.randn(3, 2), torch.randn(4, 5), weights, i, j
    expected = interaction_sums.postmix(*args)

    with (
        patch.object(custom_kernels, "indexmul", wraps=custom_kernels.indexmul) as indexmul,
        patch.object(custom_kernels, "envsum", wraps=custom_kernels.envsum) as envsum,
    ):
        # Fail during warmup. The surviving sum must run with autograd and be reused next time.
        envsum.side_effect = torch.OutOfMemoryError("environment too large")
        with pytest.warns(RuntimeWarning, match=r"postmix failed.*premix.*\nerror message: .*environment too large"):
            actual = custom_kernels.interaction_sum(*args)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), weights), torch.autograd.grad(expected.sum(), weights))
        torch.testing.assert_close(custom_kernels.interaction_sum(*args), expected)
        envsum.assert_called_once()

        # Now fail on the cached choice without changing the cache key.
        envsum.side_effect = None
        indexmul.side_effect = ValueError("premix unavailable")
        with pytest.warns(RuntimeWarning, match="premix failed.*postmix"):
            torch.testing.assert_close(custom_kernels.interaction_sum(*args), expected)
        indexmul.reset_mock()
        torch.testing.assert_close(custom_kernels.interaction_sum(*args), expected)
        indexmul.assert_not_called()
    custom_kernels.clear_schedule_cache()


def test_auto_schedule_both_fail(kernel_settings):
    kernel_settings.INTERACTION_SCHEDULE = "auto"
    custom_kernels.set_custom_kernels("pytorch")
    custom_kernels.clear_schedule_cache()
    i, j = torch.tensor([[0, 1, 0], [1, 2, 1]])
    args = torch.randn(3, 2), torch.randn(4, 5), torch.randn(2, 3, 5), i, j
    first, second = ValueError("premix unavailable"), RuntimeError("postmix unavailable")
    with patch.object(custom_kernels, "indexmul", side_effect=first), patch.object(custom_kernels, "envsum", side_effect=second):
        with pytest.raises(ExceptionGroup) as caught:
            custom_kernels.interaction_sum(*args)
    assert caught.value.exceptions == (first, second)
    assert not interaction_sums._schedule_cache


@pytest.mark.parametrize("hop", [False, True])
def test_layer_schedules(kernel_settings, hop):
    custom_kernels.set_custom_kernels("pytorch")
    args = 3, 5, 2, 0.5, 3.0, 4.0, GaussianSensitivityModule
    i, j = torch.tensor([[0, 1, 0], [1, 2, 1]])
    inputs = [torch.randn(4, 3), i, j, torch.tensor([1.1, 1.4, 1.1])]
    if hop:
        layer = HOPInteractionLayer(*args, n_max=2, l_max=1, group_norm=False, group_norm_eps=1e-5)
        inputs.append(torch.randn(3, 4))
    else:
        layer = InteractLayer(*args)
    kernel_settings.INTERACTION_SCHEDULE = "postmix"
    expected = layer(*inputs)
    kernel_settings.INTERACTION_SCHEDULE = "premix"
    torch.testing.assert_close(layer(*inputs), expected)
