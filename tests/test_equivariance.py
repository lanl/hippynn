"""
Check that every value in a graph changes as it should when the systems are changed.

If the systems and atoms are put in another order, then the rows of a value must follow, as declared by its index state.
If the systems are rotated, reflected or translated, then a value must stay the same or move with them.
"""

import itertools

import numpy as np
import pytest
import torch

from hippynn.graphs import GraphModule, IdxType, find_relatives, get_subgraph, networks
from hippynn.graphs.nodes.base import IndexNode, InputNode, MultiNode
from hippynn.graphs.nodes.tags import PairIndexer

from conftest import ignore_sensitivity_warning


@pytest.fixture
def network_parameters(network_parameters):
    return network_parameters | {
        "possible_species": [0, 1, 6, 8],
        "dist_soft_min": 0.8,
        "dist_soft_max": 3.5,
        "dist_hard_max": 4.0,
        "n_interaction_layers": 2,
    }


@pytest.fixture
def bond_parameters(bond_parameters):
    return bond_parameters | {"dist_soft_max": 3.0, "dist_hard_max": 3.5}


@pytest.fixture(
    params=[networks.Hipnn, networks.HipnnVec, networks.HipnnQuad, networks.HipHopnn], ids=lambda c: c.__name__
)
def neural_network_node(request, input_nodes, network_parameters):
    torch.manual_seed(0)
    return request.param("HIPNN", input_nodes, module_kwargs=network_parameters, periodic=True)


@pytest.fixture
def systems():
    """Systems with different elements, sizes and skewed cells. Blank atoms are last."""
    rng = torch.Generator().manual_seed(0)
    species = torch.tensor([[8, 1, 1, 6, 0, 0], [6, 8, 1, 1, 1, 6], [1, 6, 6, 8, 1, 0], [6, 1, 8, 1, 0, 0]])
    cell = 4.5 * torch.eye(3, dtype=torch.float64) + 0.5 * torch.rand(4, 3, 3, generator=rng, dtype=torch.float64)
    grid = torch.tensor(list(itertools.product([0.0, 0.5], repeat=3)), dtype=torch.float64)[:6]
    fractional = grid + 0.1 * torch.rand(4, 6, 3, generator=rng, dtype=torch.float64)
    return {"species": species, "coordinates": (fractional @ cell) * (species != 0).unsqueeze(2), "cell": cell}


def evaluate(nodes, systems):
    """
    Find the value of each node needed for ``nodes``, including outputs that are not used.
    :return: dictionary from nodes to lists of arrays
    """
    subgraph = get_subgraph(nodes)
    unused = [
        child for node in subgraph for child in node.children if isinstance(child, IndexNode) and child not in subgraph
    ]
    wires = [node for node in [*subgraph, *unused] if not isinstance(node, (InputNode, MultiNode))]
    inputs = find_relatives(nodes, InputNode)
    model = GraphModule(inputs, wires).double().eval()
    values = model(*[systems[node.db_name] for node in inputs])

    arrays = {}
    for node, value in zip(wires, values):
        value = value if isinstance(value, (list, tuple)) else [value]
        # Integers hold positions of systems, atoms or pairs in other arrays, or numbers of them.
        arrays[node] = [
            v.detach() for v in value if torch.is_tensor(v) and (v.is_floating_point() or v.dtype == torch.bool)
        ]
    return arrays


def pair_orders(nodes, before, after, names_before, names_after, matrix=torch.eye(3, dtype=torch.float64)):
    """
    Match the pairs of two versions of the same systems, since pairs can be found in any order.

    :param names_before: a number for each real atom, used to recognize it in ``names_after``
    :param matrix: rotation from ``before`` to ``after``
    :return: dictionary from the number of pairs to two orders, which give the same list of pairs
    """
    orders = {}
    for indexer in {node for node in get_subgraph(nodes) if isinstance(node, PairIndexer)}:
        outputs = [indexer.pair_first, indexer.pair_second, indexer.pair_coord]
        inputs = find_relatives(outputs, InputNode)
        model = GraphModule(inputs, outputs).double()
        tables = []
        for systems, names, turn_back in (before, names_before, torch.eye(3, dtype=torch.float64)), (
            after,
            names_after,
            matrix.T,
        ):
            first, second, coord = model(*[systems[node.db_name] for node in inputs])
            coord = coord.detach().reshape(len(first), 3) @ turn_back
            tables.append(np.column_stack([names[first], names[second], coord.round(decimals=5)]))
        found = [np.lexsort(table.T[::-1]) for table in tables]
        np.testing.assert_allclose(tables[0][found[0]], tables[1][found[1]], atol=2e-5)
        orders[len(tables[0])] = found
    return orders


def same(first, second):
    # Some constants of HIP-HOP-NN are computed in single precision.
    return first.shape == second.shape and torch.allclose(first.double(), second.double(), rtol=1e-5, atol=1e-5)


def wrong_order(nodes, systems):
    """
    Put the systems and atoms in another order.
    :return: number of values checked, and the nodes which did not follow as declared by their index state
    """
    rng = torch.Generator().manual_seed(1)
    n_systems, n_atoms = systems["species"].shape
    n_real = (systems["species"] != 0).sum(1)
    system_order = torch.randperm(n_systems, generator=rng)
    atom_order = torch.stack(
        [
            torch.cat([torch.randperm(int(n_real[i]), generator=rng), torch.arange(int(n_real[i]), n_atoms)])
            for i in system_order
        ]
    )

    def reorder(array):
        return array[system_order[:, None], atom_order]

    shuffled = {
        "species": reorder(systems["species"]),
        "coordinates": reorder(systems["coordinates"]),
        "cell": systems["cell"][system_order],
    }
    before, after = evaluate(nodes, systems), evaluate(nodes, shuffled)

    names = torch.arange(n_systems * n_atoms).reshape(n_systems, n_atoms)
    names_before = names[systems["species"] != 0]
    names_after = reorder(names)[shuffled["species"] != 0]
    follow = torch.argsort(names_before)[torch.searchsorted(names_before, names_after)]

    pairs = pair_orders(nodes, systems, shuffled, names_before, names_after)

    def is_right(state, first, second):
        if state is IdxType.Scalar:
            return same(first, second)
        if state is IdxType.Systems:
            return len(first) == n_systems and same(first[system_order], second)
        if state is IdxType.SysAtom:
            return first.shape[:2] == (n_systems, n_atoms) and same(reorder(first), second)
        if state is IdxType.Atoms:
            return len(first) == len(follow) and same(first[follow], second)
        if state is IdxType.Pairs:
            return (
                len(first) == len(second)
                and len(first) in pairs
                and same(first[pairs[len(first)][0]], second[pairs[len(first)][1]])
            )

    known = IdxType.Scalar, IdxType.Systems, IdxType.SysAtom, IdxType.Atoms, IdxType.Pairs
    checks = [
        (node, is_right(node.index_state, *arrays))
        for node in before
        if node.index_state in known
        for arrays in zip(before[node], after[node], strict=True)
    ]
    return len(checks), [node for node, right in checks if not right]


def kinds_of_change(nodes, systems, matrix, shift):
    """
    Rotate or reflect the systems with a matrix, then translate each by a row of ``shift``.
    :return: dictionary from nodes to how they change: "same", "vector", "tensor", "position", or "wrong"
    """
    real = (systems["species"] != 0).unsqueeze(2)
    turned = systems | {
        "coordinates": (systems["coordinates"] @ matrix + shift.unsqueeze(1)) * real,
        "cell": systems["cell"] @ matrix,
    }
    system_index = real.squeeze(2).nonzero()[:, 0]
    shifts = {IdxType.SysAtom: shift.unsqueeze(1) * real, IdxType.Atoms: shift[system_index]}
    before, after = evaluate(nodes, systems), evaluate(nodes, turned)
    names = torch.arange(int((systems["species"] != 0).sum()))
    pairs = pair_orders(nodes, systems, turned, names, names, matrix)
    kinds = {}
    for node in before:
        for first, second in zip(before[node], after[node], strict=True):
            if node.index_state is IdxType.Pairs:
                first, second = first[pairs[len(first)][0]], second[pairs[len(second)][1]]
            if same(first, second):
                kind = "same"
            elif first.shape[-1:] == (3,) and same(first @ matrix, second):
                kind = "vector"
            elif first.shape[-2:] == (3, 3) and same(matrix.T @ first @ matrix, second):
                kind = "tensor"
            elif first.shape[-1:] == (9,) and same(
                (matrix.T @ first.unflatten(-1, (3, 3)) @ matrix).flatten(-2), second
            ):
                kind = "tensor"
            elif (
                node.index_state in shifts
                and first.shape[-1:] == (3,)
                and same(first @ matrix + shifts[node.index_state], second)
            ):
                kind = "position"
            else:
                kind = "wrong"
            kinds.setdefault(node, set()).add(kind)
    return kinds


@ignore_sensitivity_warning
def test_order_of_systems_and_atoms(example_all_target_nodes, systems):
    n_checked, wrong = wrong_order(example_all_target_nodes, systems)
    assert not wrong
    assert n_checked > 50


# How the outputs in the fixture change when the systems are rotated. The others are the same.
TURNING = {
    "dipole": "vector",
    "c.dipole": "vector",
    "quadrupole": "tensor",
    "F_E": "vector",
    "F_T": "vector",
    "StressForceCalculator.forces": "vector",
    "StressForceCalculator.stress": "tensor",
}


@ignore_sensitivity_warning
@pytest.mark.parametrize("determinant", [1, -1], ids=["rotate", "reflect"])
def test_rotations_and_reflections(example_all_target_nodes, systems, determinant):
    matrix = torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(2), dtype=torch.float64))[0]
    matrix = matrix * torch.linalg.det(matrix) * determinant
    kinds = kinds_of_change(example_all_target_nodes, systems, matrix, torch.zeros(4, 3, dtype=torch.float64))
    assert not [node for node, kind in kinds.items() if "wrong" in kind]
    for node in example_all_target_nodes:
        assert kinds[node.main_output] == {TURNING.get(node.main_output.name, "same")}


@ignore_sensitivity_warning
def test_translations(example_all_target_nodes, systems):
    shift = 5 * torch.randn(4, 3, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    kinds = kinds_of_change(example_all_target_nodes, systems, torch.eye(3, dtype=torch.float64), shift)
    # The moments of systems which are not neutral depend on the origin.
    assert {node.name for node, kind in kinds.items() if "wrong" in kind} == {"dipole", "quadrupole"}
    for node in example_all_target_nodes:
        if node.main_output.name not in ("dipole", "quadrupole"):
            assert kinds[node.main_output] == {"same"}
