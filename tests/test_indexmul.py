"""Indexed bilinear primitives, their environment adapters and interaction schedules."""

import pytest
import torch

from hippynn import custom_kernels, settings
from hippynn.custom_kernels.env import env_pytorch
from hippynn.custom_kernels.registry import IndexMulKernels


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
