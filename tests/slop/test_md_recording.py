import pytest
import torch

from hippynn.molecular_dynamics import LangevinDynamics, MolecularDynamics, Variable, VelocityVerlet
from hippynn.molecular_dynamics.md import ASELangevinDynamics


@pytest.mark.parametrize("dynamics", [VelocityVerlet, LangevinDynamics, ASELangevinDynamics])
def test_recorded_frames_do_not_change(dynamics):
    class HarmonicModel:
        inputs = []

        def __call__(self, batch_size=None):
            return {"force": -atoms.data["position"]}

    settings = {} if dynamics is VelocityVerlet else {"temperature_K": 300, "frix": 0.01}
    start = torch.rand(1, 5, 3)
    data = {"position": start, "velocity": start, "acceleration": -start, "mass": torch.ones(1, 5, 1)}
    data = {name: array.clone() for name, array in data.items()}
    atoms = Variable("atoms", data, updater=dynamics("force", **settings))
    md = MolecularDynamics([atoms], HarmonicModel())

    md.run(dt=1.0, n_steps=1, record_every=1)
    first = md.get_data()
    md.run(dt=1.0, n_steps=3, record_every=1)
    for name, frames in md.get_data().items():
        assert torch.equal(frames[0], first[name][0]), name
