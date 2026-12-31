"""
Check that every value in a graph changes as it should when the systems are changed.

If the systems and atoms are permuted, then a value must be permuted in the same way, as declared by its index state.
If the systems are rotated or reflected, then a value must transform as a scalar, a vector or a tensor.
If the systems are translated, then only positions, and moments of charged systems, may change.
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


@pytest.fixture(params=[networks.Hipnn, networks.HipnnVec, networks.HipnnQuad, networks.HipHopnn], ids=lambda c: c.__name__)
def neural_network_node(request, input_nodes, network_parameters):
    torch.manual_seed(0)
    return request.param("HIPNN", input_nodes, module_kwargs=network_parameters, periodic=True)


@pytest.fixture
def systems():
    """
    Systems with different elements, sizes and skewed cells. ``atom_index`` numbers the real atoms, to recognize them later.
    """
    rng = torch.Generator().manual_seed(0)
    species = torch.tensor([[8, 1, 1, 6, 0, 0], [6, 8, 1, 1, 1, 6], [1, 6, 6, 8, 1, 0], [6, 1, 8, 1, 0, 0]])
    cell = 4.5 * torch.eye(3, dtype=torch.float64) + 0.5 * torch.rand(4, 3, 3, generator=rng, dtype=torch.float64)
    grid = torch.tensor(list(itertools.product([0.0, 0.5], repeat=3)), dtype=torch.float64)[:6]
    fractional = grid + 0.1 * torch.rand(4, 6, 3, generator=rng, dtype=torch.float64)
    real = species != 0
    return {
        "species": species,
        "coordinates": (fractional @ cell) * real.unsqueeze(2),
        "cell": cell,
        "atom_index": real.flatten().cumsum(0).reshape(real.shape) - 1,
    }


def evaluate(nodes, systems):
    """
    Find the values of all nodes needed for ``nodes``, including outputs that are not used.

    Pairs can be found in any order, so values for pairs are sorted by the indices of the two atoms, and then by distance.
    The cells are wider than the cutoff, so no atom is paired with its own images, which would have equal distances.

    :return: dictionary from (node, position in its list of values) to array
    """
    # Nodes with several outputs give a tuple, so evaluate each of their outputs instead.
    subgraph = get_subgraph(nodes)
    all_outputs = {child for node in subgraph for child in node.children if isinstance(child, IndexNode)}
    single_nodes = [node for node in {*subgraph, *all_outputs} if not isinstance(node, (InputNode, MultiNode))]

    inputs = find_relatives(nodes, InputNode)
    model = GraphModule(inputs, single_nodes).double().eval()
    values = dict(zip(single_nodes, model(*[systems[node.db_name] for node in inputs]), strict=True))

    # Find the permutation that sorts the pairs of each pair finder. The last key of lexsort is the most important one.
    # The pair finders of a graph have different cutoffs, so the number of pairs tells which one a value belongs to.
    atom_index = systems["atom_index"][systems["species"] != 0]
    pair_permutations = {}
    for finder in find_relatives(nodes, PairIndexer):
        first, second = atom_index[values[finder.pair_first]], atom_index[values[finder.pair_second]]
        pair_permutations[len(first)] = np.lexsort([values[finder.pair_dist].detach(), second, first])

    # Some values are lists, such as the features of each interaction layer, so store each array on its own.
    arrays = {}
    for node, value in values.items():
        for i, array in enumerate(value if isinstance(value, (list, tuple)) else [value]):
            # Integers hold positions of systems, atoms or pairs in other arrays, or numbers of them.
            if torch.is_tensor(array) and (array.is_floating_point() or array.dtype == torch.bool):
                if node.index_state is IdxType.Pairs:
                    array = array[pair_permutations[len(array)]]
                arrays[node, i] = array.detach().double()
    return arrays


def is_close(first, second):
    # Some constants of HIP-HOP-NN are computed in single precision.
    return first.shape == second.shape and torch.allclose(first, second, rtol=1e-5, atol=1e-5)


@ignore_sensitivity_warning
def test_permutations(example_all_target_nodes, systems):
    rng = torch.Generator().manual_seed(1)
    n_systems, n_atoms_max = systems["species"].shape

    # Blank atoms are permuted too, so they end up between the real ones.
    system_permutation = torch.randperm(n_systems, generator=rng)
    atom_permutations = torch.stack([torch.randperm(n_atoms_max, generator=rng) for _ in range(n_systems)])

    def permute_atoms(array):
        return array[system_permutation[:, None], atom_permutations]

    permuted = {name: permute_atoms(systems[name]) for name in ("species", "coordinates", "atom_index")}
    permuted["cell"] = systems["cell"][system_permutation]

    # For arrays with only the real atoms: where each atom of the permuted systems was before.
    flat_permutation = permuted["atom_index"][permuted["species"] != 0]

    # How to permute a value, for each index state. Values with other index states are not checked.
    permute = {
        IdxType.Scalar: lambda array: array,
        IdxType.Systems: lambda array: array[system_permutation],
        IdxType.SysAtom: permute_atoms,
        IdxType.Atoms: lambda array: array[flat_permutation],
        IdxType.Pairs: lambda array: array,  # These are sorted by ``evaluate``.
    }

    before, after = evaluate(example_all_target_nodes, systems), evaluate(example_all_target_nodes, permuted)

    checked = [(node, i) for node, i in before if node.index_state in permute]
    assert len(checked) > 50
    assert not [(node, i) for node, i in checked if not is_close(permute[node.index_state](before[node, i]), after[node, i])]


def find_tensor_rank(before, after, matrix):
    """
    :return: 0 for a scalar, 1 for a vector, 2 for a tensor, or None if the value doesn't transform like any of these
    """
    # Vectors are rows, so they are multiplied by the matrix from the right. The shape decides which ranks are possible.
    transformed = {0: before}
    if before.shape[-1:] == (3,):
        transformed[1] = before @ matrix
    if before.shape[-2:] == (3, 3):
        transformed[2] = matrix.T @ before @ matrix
    if before.shape[-1:] == (9,):  # A flattened tensor
        transformed[2] = before @ torch.kron(matrix, matrix)

    return next((rank for rank, expected in transformed.items() if is_close(expected, after)), None)


# Tensor ranks of the outputs in the fixture. The others are scalars.
TENSOR_RANKS = {
    "dipole": 1,
    "c.dipole": 1,
    "quadrupole": 2,
    "F_E": 1,
    "F_T": 1,
    "StressForceCalculator.forces": 1,
    "StressForceCalculator.stress": 2,
}


@ignore_sensitivity_warning
@pytest.mark.parametrize("determinant", [1, -1], ids=["rotation", "reflection"])
def test_rotations_and_reflections(example_all_target_nodes, systems, determinant):
    matrix = torch.nn.init.orthogonal_(torch.empty(3, 3, dtype=torch.float64), generator=torch.Generator().manual_seed(2))
    # The determinant is 1 or -1, and changing the sign of a 3x3 matrix changes the sign of its determinant.
    matrix = matrix * torch.linalg.det(matrix) * determinant
    transformed = systems | {"coordinates": systems["coordinates"] @ matrix, "cell": systems["cell"] @ matrix}

    before, after = evaluate(example_all_target_nodes, systems), evaluate(example_all_target_nodes, transformed)

    # Everything in the graph must transform in one of the known ways, and the outputs in the expected way.
    ranks = {key: find_tensor_rank(before[key], after[key], matrix) for key in before}
    assert not [key for key, rank in ranks.items() if rank is None]
    for node in example_all_target_nodes:
        assert ranks[node.main_output, 0] == TENSOR_RANKS.get(node.main_output.name, 0)


@ignore_sensitivity_warning
def test_translations(example_all_target_nodes, systems):
    # Each system moves by its own vector, and blank atoms move too.
    shift = 5 * torch.randn(4, 1, 3, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    translated = systems | {"coordinates": systems["coordinates"] + shift}

    before, after = evaluate(example_all_target_nodes, systems), evaluate(example_all_target_nodes, translated)

    changed = {node.name for node, i in before if not is_close(before[node, i], after[node, i])}
    positions = {"coordinates[IdxType.Atoms]", "Strain_inducer.strained_coordinates"}
    # The moments of systems which are not neutral depend on the origin.
    assert changed == positions | {"dipole", "quadrupole"}
