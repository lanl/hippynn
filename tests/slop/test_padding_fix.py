import pytest
import torch
import hippynn
from hippynn.graphs.nodes.pairs import Memory, OpenPairIndexer, PeriodicPairIndexer, PeriodicPairIndexerMemory, SparsePairIndexer, NumpyDynamicPairs, KDTreePairs, KDTreePairsMemory
from hippynn.interfaces.ase_interface import ASEPairNode
from test_sparse_neighbors import _torch_device


def pairs_with_blanks(pairfinder_cls, columns):
    """Pairs of two systems with 3 and 2 atoms, stored in the given columns of 5, with atoms numbered by system."""
    from hippynn.graphs import GraphModule
    from hippynn.graphs.nodes.inputs import SpeciesNode, PositionsNode, CellNode
    from hippynn.graphs.nodes.indexers import acquire_encoding_padding

    device = _torch_device()
    sp, pos, cell = SpeciesNode("Z"), PositionsNode("R"), CellNode("C")
    enc, pidxer = acquire_encoding_padding(sp, species_set=[0, 1])
    is_open = issubclass(pairfinder_cls, OpenPairIndexer)
    kwargs = {"skin": 0.01} if issubclass(pairfinder_cls, Memory) else {}
    pairs = pairfinder_cls(
        "pairs", (pos, enc, pidxer) if is_open else (pos, enc, pidxer, cell), dist_hard_max=1.5, **kwargs
    )
    computer = GraphModule([sp, pos, cell], [pairs.pair_first, pairs.pair_second, pairs.pair_dist]).to(device)

    atoms = [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.1, 0.0]], [[2.0, 2.0, 2.0], [2.0, 2.0, 3.2]]]
    species = torch.zeros(2, 5, dtype=torch.long, device=device)
    positions = torch.zeros(2, 5, 3, dtype=torch.float64, device=device)
    for i, (system, cols) in enumerate(zip(atoms, columns)):
        species[i, cols] = 1
        positions[i, cols] = torch.tensor(system, dtype=torch.float64, device=device)
    cells = 4.0 * torch.eye(3, dtype=torch.float64, device=device).expand(2, 3, 3)

    first, second, dist = computer(species, positions, cells)
    return sorted((i, j, round(d, 6)) for i, j, d in zip(first.tolist(), second.tolist(), dist.tolist()))


@pytest.mark.parametrize("columns", [([2, 3, 4], [3, 4]), ([0, 2, 4], [1, 3]), ([0, 1, 2], [3, 4])])
@pytest.mark.parametrize(
    "pairfinder_cls",
    [
        OpenPairIndexer,
        PeriodicPairIndexer,
        PeriodicPairIndexerMemory,
        SparsePairIndexer,
        NumpyDynamicPairs,
        ASEPairNode,
        KDTreePairs,
        KDTreePairsMemory,
    ],
)
def test_blanks_anywhere(pairfinder_cls, columns):
    # Blank atoms may be in any position, not only after the real atoms.
    expected = pairs_with_blanks(pairfinder_cls, ([0, 1, 2], [0, 1]))
    assert len(expected) == 8
    assert pairs_with_blanks(pairfinder_cls, columns) == expected


def test_blanks_anywhere_static_images():
    from hippynn.layers.indexers import PaddingIndexer
    from hippynn.layers.pairs.periodic import StaticImagePeriodicPairIndexer

    finder, cells = StaticImagePeriodicPairIndexer(dist_hard_max=1.5), 4.0 * torch.eye(3).unsqueeze(0)

    def n_pairs(cols):
        nonblank, positions = torch.zeros(1, 4, dtype=torch.bool), torch.zeros(1, 4, 3)
        nonblank[0, cols], positions[0, cols[1]] = True, torch.tensor([1.0, 0.0, 0.0])
        _, real_atoms, inv_real_atoms, *_ = PaddingIndexer()(nonblank, nonblank)
        return len(finder(positions, nonblank, real_atoms, inv_real_atoms, cells)[0])

    assert n_pairs([0, 1]) == n_pairs([2, 3]) == n_pairs([0, 3]) == 2


@pytest.mark.parametrize("vector_type", ["random", "one-hot"])
def test_hvp_vector_blanks_anywhere(vector_type):
    from hippynn.layers.physics import HVPVector

    nonblank = torch.tensor([[False, True, False, True], [True, True, False, False]])
    vector = HVPVector(vector_type)(torch.zeros(2, 4, 3), nonblank)
    assert not vector[~nonblank].any()
    torch.testing.assert_close(vector.square().sum(dim=(1, 2)), torch.ones(2))
    if vector_type == "random":
        assert vector[nonblank].all()
