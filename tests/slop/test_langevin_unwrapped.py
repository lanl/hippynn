import torch

from hippynn.molecular_dynamics.md import ASELangevinDynamics, Variable


def test_unwrapped_positions_follow_positions():
    torch.manual_seed(0)
    # The atoms stay in the middle of the cell, so nothing is wrapped.
    start = 50 + torch.rand(1, 5, 3, dtype=torch.float64)
    data = {
        "position": start,
        "velocity": torch.zeros_like(start),
        "acceleration": torch.zeros_like(start),
        "mass": torch.ones(1, 5, 1, dtype=torch.float64),
        "cell": 100 * torch.eye(3, dtype=torch.float64)[None],
    }
    dynamics = ASELangevinDynamics("force", temperature_K=300, frix=0.01, fix_cm=False)
    atoms = Variable("atoms", data, updater=dynamics)
    for _ in range(10):
        dynamics.pre_step(1.0)
    torch.testing.assert_close(atoms.data["unwrapped_position"], atoms.data["position"])
