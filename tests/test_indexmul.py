"""Indexed bilinear primitives, their environment adapters and interaction schedules."""

import pytest
import torch

from hippynn import custom_kernels, settings
from hippynn.custom_kernels.env import env_pytorch
from hippynn.custom_kernels import schedules
from hippynn.custom_kernels.registry import IndexMulKernels
from hippynn.custom_kernels.tensor_env import tensor_env_pytorch
from hippynn.layers.hiplayers.interactions import HOPInteractionLayer, InteractLayer
from hippynn.layers.hiplayers.sensitivity import GaussianSensitivityModule


@pytest.fixture
def indexmul_backend(monkeypatch, request):
    name = request.param
    if name not in IndexMulKernels.get_available_implementations():
        pytest.skip(f"indexmul implementation {name} unavailable")
    monkeypatch.setattr(custom_kernels, "indexmul", IndexMulKernels.get_implementation(name).indexmul)
    return "cuda" if name == "triton" else "cpu"


@pytest.mark.parametrize("indexmul_backend", ["pytorch", "numba", "triton"], indirect=True)
@pytest.mark.parametrize("empty", [False, True])
def test_indexmul(indexmul_backend, empty):
    device = indexmul_backend
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(3, 2, 2, 3, generator=gen, dtype=torch.float64).to(device).requires_grad_()
    z = torch.randn(2, 3, 2, 3, generator=gen, dtype=torch.float64).to(device).requires_grad_()
    # Repeated pairs and both interior and trailing empty output rows.
    alpha, beta, gamma = torch.tensor([[0, 2, 1, 0], [1, 0, 1, 1], [2, 0, 0, 2]], device=device)[:, :0 if empty else 4]
    result = custom_kernels.indexmul(x, z, alpha, beta, gamma, 4)
    expected = torch.einsum("puck,pvck->puvc", x[alpha], z[beta])
    torch.testing.assert_close(result, x.new_zeros(4, 2, 3, 2).index_add_(0, gamma, expected))
    fn = lambda a, b: custom_kernels.indexmul(a, b, alpha, beta, gamma, 4)
    assert torch.autograd.gradcheck(fn, (x, z), fast_mode=True)
    assert torch.autograd.gradgradcheck(fn, (x, z), fast_mode=True)


@pytest.mark.parametrize("implementation", IndexMulKernels.get_available_implementations())
def test_indexmul_env_dispatch(monkeypatch, implementation):
    active = custom_kernels.CUSTOM_KERNELS_ACTIVE
    try:
        with monkeypatch.context() as m:
            m.setattr(settings, "USE_ENV_KERNELS", "indexmul")
            m.setattr(settings, "USE_INDEXMUL_KERNELS", implementation)
            custom_kernels.set_custom_kernels("pytorch")
            device = "cuda" if implementation == "triton" else "cpu"
            i, j = torch.tensor([[0, 1, 0], [1, 2, 1]], device=device)
            s, z, e = (torch.randn(shape, device=device) for shape in [(3, 2), (4, 5), (4, 2, 5)])
            for name, args in [("envsum", (s, z)), ("sensesum", (e, z)), ("featsum", (e, s))]:
                result = getattr(custom_kernels, name)(*args, i, j)
                torch.testing.assert_close(result, getattr(env_pytorch, name)(*args, i, j))
    finally:
        custom_kernels.set_custom_kernels(active)


@pytest.mark.parametrize("indexmul_backend", ["pytorch", "numba", "triton"], indirect=True)
@pytest.mark.parametrize("angular", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_schedule_gradients(indexmul_backend, monkeypatch, angular, empty):
    monkeypatch.setattr(custom_kernels, "envsum", env_pytorch.envsum)
    monkeypatch.setattr(custom_kernels, "tensor_envsum", tensor_env_pytorch.tensor_envsum)
    device = indexmul_backend
    gen = torch.Generator().manual_seed(0)
    p = 0 if empty else 4
    i, j = torch.tensor([[0, 2, 0, 2], [2, 1, 2, 0]], device=device)[:, :p]
    shapes = [(p, 2), (4, 3), (2, 5, 3)]
    if angular:
        shapes.append((p, 3))
    inputs = [torch.randn(shape, generator=gen, dtype=torch.float64).to(device).requires_grad_() for shape in shapes]

    def evaluate(schedule):
        monkeypatch.setattr(settings, "INTERACTION_SCHEDULE", schedule)
        y = custom_kernels.interaction_sum(*inputs[:3], i, j, *inputs[3:])
        gradients = torch.autograd.grad(y.square().sum(), inputs, create_graph=True)
        force_grads = torch.autograd.grad(gradients[0].square().sum(), inputs)
        return y, gradients, force_grads

    torch.testing.assert_close(evaluate("premix"), evaluate("postmix"))


def test_auto_schedule(monkeypatch):
    monkeypatch.setattr(settings, "INTERACTION_SCHEDULE", "auto")
    monkeypatch.setattr(custom_kernels, "envsum", env_pytorch.envsum)
    monkeypatch.setattr(schedules, "_schedule_cache", {})
    i, j = torch.tensor([[0, 1, 0], [1, 2, 1]])
    args = torch.randn(3, 2), torch.randn(4, 5), torch.randn(2, 3, 5), i, j
    expected = schedules.postmix(*args)
    torch.testing.assert_close(custom_kernels.interaction_sum(*args), expected)
    assert len(schedules._schedule_cache) == 1
    torch.testing.assert_close(custom_kernels.interaction_sum(*args), expected)
    monkeypatch.setattr(custom_kernels, "envsum", lambda *args: env_pytorch.envsum(*args))
    torch.testing.assert_close(custom_kernels.interaction_sum(*args), expected)
    assert len(schedules._schedule_cache) == 2


@pytest.mark.parametrize("hop", [False, True])
def test_layer_schedules(monkeypatch, hop):
    monkeypatch.setattr(custom_kernels, "envsum", env_pytorch.envsum)
    monkeypatch.setattr(custom_kernels, "tensor_envsum", tensor_env_pytorch.tensor_envsum)
    args = 3, 5, 2, 0.5, 3.0, 4.0, GaussianSensitivityModule
    i, j = torch.tensor([[0, 1, 0], [1, 2, 1]])
    inputs = [torch.randn(4, 3), i, j, torch.tensor([1.1, 1.4, 1.1])]
    if hop:
        layer = HOPInteractionLayer(*args, n_max=2, l_max=1, group_norm=False, group_norm_eps=1e-5)
        inputs.append(torch.randn(3, 4))
    else:
        layer = InteractLayer(*args)
    monkeypatch.setattr(settings, "INTERACTION_SCHEDULE", "postmix")
    expected = layer(*inputs)
    monkeypatch.setattr(settings, "INTERACTION_SCHEDULE", "premix")
    torch.testing.assert_close(layer(*inputs), expected)
