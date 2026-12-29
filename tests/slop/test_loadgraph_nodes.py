import io

import pytest
import torch

from hippynn.graphs import GraphModule, inputs, make_ensemble, networks, physics, targets
from hippynn.graphs.nodes.indexers import acquire_encoding_padding
from hippynn.graphs.nodes.pairs import OpenPairIndexer, PairFilter, SparsePairIndexer
from hippynn.serializer import loadgraph, savegraph

Z = torch.tensor([[1, 1, 1], [1, 1, 0]])
R = 3 * torch.eye(3).expand(2, 3, 3)
CELL = 10 * torch.eye(3).expand(2, 3, 3)


@pytest.fixture
def make_model(network_parameters):
    def make_model():
        species = inputs.SpeciesNode(db_name="Z")
        positions = inputs.PositionsNode(db_name="R")
        network = networks.Hipnn("HIPNN", (species, positions), module_kwargs=dict(network_parameters))
        energy = targets.HEnergyNode("energy", network, db_name="E")
        return species, positions, network, energy

    return make_model


def assert_same_after_loading(graph, *arrays):
    file = io.BytesIO()
    savegraph(graph, file, filetype="pt")
    file.seek(0)
    loaded = loadgraph(file, filetype="pt")
    assert [n.name for n in loaded.nodes_to_compute] == [n.name for n in graph.nodes_to_compute]
    for value, expected in zip(loaded(*arrays), graph(*arrays), strict=True):
        torch.testing.assert_close(value, expected)
    return loaded


@pytest.mark.parametrize("pair_class", [OpenPairIndexer, SparsePairIndexer])
def test_load_pair_filter(pair_class):
    nodes = [inputs.SpeciesNode(db_name="Z"), inputs.PositionsNode(db_name="R")]
    arrays = [Z, R]
    if pair_class is SparsePairIndexer:
        nodes.append(inputs.CellNode(db_name="C"))
        arrays.append(CELL)
    encoder, padding = acquire_encoding_padding(nodes[0], species_set=[0, 1])
    pairs = pair_class("pairs", (nodes[1], encoder, padding, *nodes[2:]), dist_hard_max=6.0)
    filtered = PairFilter("filtered", pairs, dist_hard_max=4.0)

    loaded = assert_same_after_loading(GraphModule(nodes, [filtered.out_pair_dist, filtered.out_pair_coord]), *arrays)
    loaded_filter = loaded.nodes_to_compute[0].parents[0]
    assert loaded_filter.output_names == filtered.output_names


def test_load_multi_gradient(make_model):
    species, positions, network, energy = make_model()
    gradient = physics.MultiGradientNode("gradient", energy, (positions,), signs=-1)
    assert_same_after_loading(GraphModule([species, positions], [gradient.children[0]]), Z, R)


def test_load_feature_nodes(make_model):
    species, positions, network, energy = make_model()
    outputs = [energy.system_energy, *reversed(network.feature_nodes)]
    assert_same_after_loading(GraphModule([species, positions], outputs), Z, R)


def test_load_ensemble(make_model):
    models = []
    for _ in range(2):
        species, positions, network, energy = make_model()
        models.append(GraphModule([species, positions], [energy.system_energy, energy.atom_energies]))
    ensemble, _ = make_ensemble(models, targets=["E", "energy.atom_energies"], quiet=True)
    assert_same_after_loading(ensemble, Z, R)
