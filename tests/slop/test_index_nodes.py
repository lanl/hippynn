"""
Tests that there is only one index node for each output of a node.
"""

import copy
import io

import pytest

from hippynn.graphs import IdxType, inputs, networks, targets
from hippynn.graphs.nodes.base.multi import IndexNode
from hippynn.serializer import loadgraph, savegraph


@pytest.fixture
def energy():
    network_parameters = {
        "possible_species": [0, 1],
        "n_features": 5,
        "n_sensitivities": 6,
        "dist_soft_min": 0.8,
        "dist_soft_max": 3.0,
        "dist_hard_max": 3.5,
        "n_interaction_layers": 2,
        "n_atom_layers": 1,
    }
    species = inputs.SpeciesNode(db_name="Z")
    positions = inputs.PositionsNode(db_name="R")
    network = networks.Hipnn("network", (species, positions), module_kwargs=network_parameters)
    return targets.HEnergyNode("energy", network)


def save_and_load(outputs):
    file = io.BytesIO()
    savegraph(outputs, file, filetype="pt")
    file.seek(0)
    return loadgraph(file, filetype="pt")


def test_existing_index_node_is_returned(energy):
    n_children = len(energy.children)

    again = IndexNode("another_name", (energy,), index=0, index_state=IdxType.Atoms)

    # It is the same node, and nothing about it has changed.
    assert again is energy.system_energy
    assert again.name == "energy.system_energy"
    assert again.index_state == IdxType.Systems
    assert len(energy.children) == n_children


def test_copy_is_a_new_node(energy):
    copied = copy.copy(energy.system_energy)

    assert copied is not energy.system_energy
    assert copied.name == "energy.system_energy"


def test_feature_nodes_are_only_made_when_asked_for(energy):
    network = energy.parents[0]
    assert not any(isinstance(child, IndexNode) for child in network.children)

    feature_nodes = network.feature_nodes

    # Asking again gives the same nodes.
    assert [child for child in network.children if isinstance(child, IndexNode)] == feature_nodes
    assert network.feature_nodes == feature_nodes


def test_loaded_feature_node_is_found_by_its_network(energy):
    network = energy.parents[0]

    loaded_energy, loaded_feature = save_and_load([energy.system_energy, network.feature_nodes[1]])

    loaded_network = loaded_feature.parents[0]
    assert loaded_network.feature_nodes[1] is loaded_feature
