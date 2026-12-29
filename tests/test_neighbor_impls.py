import pytest

import torch
import hippynn
from conftest import ignore_sensitivity_warning
import inspect

from hippynn.graphs.nodes.pairs import (
    Memory,
    OpenPairIndexer,
    PeriodicPairIndexer,
    PeriodicPairIndexerMemory,
    SparsePairIndexer,
    NumpyDynamicPairs,
    KDTreePairs,
    KDTreePairsMemory,
)
from hippynn.interfaces.ase_interface import ASEPairNode

from test_sparse_neighbors import _torch_device, canonicalize_outs


def test_padded_neighlist():
    from hippynn.layers.pairs.indexing import padded_neighlist

    # Unsorted pairs with leading, interior and trailing isolated atoms.
    device = _torch_device()
    atoms = torch.empty(5, device=device)
    i, j = torch.tensor([[3, 1, 3], [4, 3, 0]], device=device)
    coords = torch.arange(9, device=device, dtype=torch.float32).reshape(3, 3).requires_grad_()
    neighbors, vectors = padded_neighlist(i, j, coords, atoms)
    assert neighbors.tolist() == [[-1, -1], [3, -1], [-1, -1], [0, 4], [-1, -1]]
    expected = coords.new_zeros((5, 2, 3))
    expected[1, 0] = coords[1]
    expected[3, 0] = coords[2]
    expected[3, 1] = coords[0]
    torch.testing.assert_close(vectors, expected)
    vectors.square().sum().backward()
    torch.testing.assert_close(coords.grad, 2 * coords)

    neighbors, vectors = padded_neighlist(i[:0], j[:0], coords[:0], atoms)
    assert neighbors.shape == (5, 0)
    assert vectors.shape == (5, 0, 3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("cutoff,supercell", [(1.8, 1), (3.99, 2)])
@pytest.mark.parametrize(
    "pairfinder_cls",
    [PeriodicPairIndexer, PeriodicPairIndexerMemory, SparsePairIndexer, NumpyDynamicPairs, ASEPairNode, KDTreePairs, KDTreePairsMemory],
)
def test_consistency(pairfinder_cls, dtype, cutoff, supercell):

    from hippynn.graphs import GraphModule
    from hippynn.graphs.nodes.inputs import SpeciesNode, PositionsNode, CellNode
    from hippynn.graphs.nodes.indexers import acquire_encoding_padding
    from hippynn.graphs.nodes.pairs import PeriodicPairIndexer
    import ase
    import ase.build

    # ase.build.
    device = _torch_device()

    # Set up input nodes
    sp = SpeciesNode("Z")
    pos = PositionsNode("R")
    cell = CellNode("C")

    # cutoff = 3.9
    pos.requires_grad = True
    # Set up and compile calculation
    enc, pidxer = acquire_encoding_padding(sp, species_set=[0, 1])
    input_nodes = (pos, enc, pidxer, cell)
    ref = PeriodicPairIndexer("ref", input_nodes, dist_hard_max=cutoff)

    if pairfinder_cls in [PeriodicPairIndexerMemory, KDTreePairsMemory]:
        skin = 0.01
        got = pairfinder_cls("got", input_nodes, dist_hard_max=cutoff, skin=skin)
    else:
        got = pairfinder_cls("got", input_nodes, dist_hard_max=cutoff)
    out_nodes = [*ref.children, *got.children]
    computer = GraphModule([sp, pos, cell], out_nodes)
    computer.to(device)

    # build a molecule and convert it to a batch of one.
    a = ase.build.molecule("biphenyl", vacuum=0.5)
    import numpy as np

    a = ase.build.make_supercell(a, supercell * np.eye(3))

    positions = torch.as_tensor(a.get_positions(), dtype=dtype, device=device).unsqueeze(0)
    n_atoms = positions.shape[1]
    nonblank = torch.ones((1, n_atoms), dtype=torch.bool, device=device)
    cells = torch.as_tensor(a.get_cell().array, dtype=dtype, device=device).unsqueeze(0)
    species_tensor = nonblank.to(torch.long)

    # Run calculation
    outputs = computer(species_tensor, positions, cells)
    outputs = {k.name: v for k, v in zip(out_nodes, outputs)}

    keys = ["pair_first", "pair_second", "cell_offsets", "pair_dist", "pair_coord"]

    refs = [outputs[f"ref.{k}"] for k in keys]
    gots = [outputs[f"got.{k}"] for k in keys]
    ref_discrete, ref_dist, ref_disp = canonicalize_outs(*refs)
    got_discrete, got_dist, got_disp = canonicalize_outs(*gots)

    got_has_grad = got_dist.requires_grad, got_disp.requires_grad
    assert all(got_has_grad)

    print("n_pairs:", ref_dist.shape[0], end=" ")  # if pytest is run in -s, we will show number of pairs.
    assert ref_dist.shape == got_dist.shape, "different number of pairs"
    assert torch.equal(ref_discrete, got_discrete), "different discrete outputs"

    # These tols can be adjusted because right now essentially all algorithms recompute using the discrete indices and the same pytorch calls.
    rtol = 1e-13 if dtype == torch.float64 else 1e-6
    atol = 0

    is_close = torch.isclose(ref_dist, got_dist, atol=atol, rtol=rtol)
    bad_rows = torch.where(~is_close)[0]
    bad_rows = torch.unique(bad_rows)
    if bad_rows.any():
        print(f"Different distances detected: {bad_rows=}\n values:{torch.stack([ref_dist,got_dist],dim=1)[bad_rows][:1]}")
        raise ValueError("Different distances detected! {bad_rows=}")
    assert torch.allclose(ref_dist, got_dist, atol=atol, rtol=rtol)

    is_close = torch.isclose(ref_disp, got_disp, atol=atol, rtol=rtol)
    bad_rows = torch.where(~is_close)[0]
    bad_rows = torch.unique(bad_rows)
    if bad_rows.any():
        print(f"Different displacements detected: {bad_rows=}\n values:{torch.stack([ref_disp,got_disp],dim=2)[bad_rows][:1]}")
        raise ValueError(f"Different displacements detected! {bad_rows=}")
    assert torch.allclose(ref_disp, got_disp, atol=atol, rtol=rtol)


def _pairs_with_blanks(pairfinder_cls, columns):
    """Pairs of two systems with 3 and 2 atoms, stored in the given columns of 5, with atoms numbered by system."""
    from hippynn.graphs import GraphModule
    from hippynn.graphs.nodes.inputs import SpeciesNode, PositionsNode, CellNode
    from hippynn.graphs.nodes.indexers import acquire_encoding_padding

    device = _torch_device()
    sp, pos, cell = SpeciesNode("Z"), PositionsNode("R"), CellNode("C")
    enc, pidxer = acquire_encoding_padding(sp, species_set=[0, 1])
    is_open = issubclass(pairfinder_cls, OpenPairIndexer)
    kwargs = {"skin": 0.01} if issubclass(pairfinder_cls, Memory) else {}
    pairs = pairfinder_cls("pairs", (pos, enc, pidxer) if is_open else (pos, enc, pidxer, cell), dist_hard_max=1.5, **kwargs)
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
    expected = _pairs_with_blanks(pairfinder_cls, ([0, 1, 2], [0, 1]))
    assert len(expected) == 8
    assert _pairs_with_blanks(pairfinder_cls, columns) == expected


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
