"""Sensitivities far from their centers, which are slow to compute with if they are denormal numbers."""

import pytest
import torch

from hippynn.layers.hiplayers.sensitivity import GaussianSensitivityModule, InverseSensitivityModule


@pytest.mark.parametrize("module", [GaussianSensitivityModule, InverseSensitivityModule])
def test_no_denormal_numbers(module):
    distances = torch.linspace(0.8, 6.4, 500, requires_grad=True)
    sensitivity = module(20, 0.85, 5.5, 6.5)
    values = sensitivity(distances)
    gradients = torch.autograd.grad(values.sum(), [distances, *sensitivity.parameters()])
    for tensor in values, *gradients:
        assert not ((tensor != 0) & (tensor.abs() < torch.finfo(tensor.dtype).tiny)).any()


@pytest.mark.parametrize("module", [GaussianSensitivityModule, InverseSensitivityModule])
def test_derivatives_with_tails(module):
    sensitivity = module(6, 0.85, 5.5, 6.5).to(torch.float64)
    distances = torch.linspace(0.9, 6.0, 9, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(sensitivity, distances)
    assert torch.autograd.gradgradcheck(sensitivity, distances)
