import pytest
import torch

from hippynn.layers.pairs import ExternalNeighbors, OpenPairIndexer, PeriodicPairIndexer


@pytest.mark.parametrize("finder", ["open", "periodic", "external"])
def test_pair_coord_direction(finder):
    """Pair coordinates point from the second atom to the first."""
    R = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.5, 0.2], [0.3, 1.2, 0.8]]])
    nonblank, real_atoms = torch.ones(1, 3, dtype=torch.bool), torch.arange(3)
    cell = 20 * torch.eye(3).unsqueeze(0)
    if finder == "open":
        _, first, second, coord = OpenPairIndexer(5.0)(R, nonblank, real_atoms, real_atoms)
    elif finder == "periodic":
        _, first, second, coord, *_ = PeriodicPairIndexer(5.0)(R, nonblank, real_atoms, real_atoms, cell)
    else:
        first, second = torch.tensor([0, 0, 1, 1, 2, 2]), torch.tensor([1, 2, 0, 2, 0, 1])
        _, first, second, coord = ExternalNeighbors(5.0)(R, real_atoms, torch.zeros(6, 3), cell, first, second)
    assert len(first) == 6
    torch.testing.assert_close(coord, R[0, first] - R[0, second])
