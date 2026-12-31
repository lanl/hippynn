import pytest
import torch
from ase import units

from hippynn.molecular_dynamics.md import ASELangevinDynamics, Variable

SPRING_UNITS = dict(force_units=units.kcal / units.mol / units.Ang, position_units=units.Ang, time_units=units.fs)


@pytest.mark.parametrize("n_systems", (1, 4, 7))
def test_ase_langevin_center_of_mass(n_systems):
    updater = ASELangevinDynamics("forces", temperature_K=300.0, frix=0.05, seed=0, **SPRING_UNITS)
    zeros = torch.zeros(n_systems, 7, 3, dtype=torch.float64)
    mass = 1.0 + torch.arange(7 * n_systems, dtype=torch.float64).reshape(n_systems, 7)
    data = {"position": zeros, "velocity": zeros.clone(), "acceleration": zeros, "mass": mass}
    Variable("atoms", data, updater=updater)
    updater.pre_step(1.0)
    # The random forces must not give a momentum to any system.
    assert data["velocity"].abs().min() > 0
    assert (data["velocity"] * mass[..., None]).sum(dim=1).abs().max() < 1e-12
