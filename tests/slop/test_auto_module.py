"""
Test the parts of AutoModule which depend on the order of the steps: expand the parents, then build the module.
"""

import pytest

from hippynn.graphs import targets
from hippynn.graphs.nodes.pairs import PairCacher, SparsePairIndexer
from hippynn.layers.targets import HEnergy
from hippynn.serializer import savegraph


def test_settings_from_expansion_reach_module(neural_network_node):
    energy = targets.HEnergyNode("energy", neural_network_node)
    assert energy.module_kwargs["feature_sizes"] == neural_network_node.torch_module.feature_sizes


def test_number_of_images_of_pair_cacher(neural_network_node, input_nodes):
    species, positions, cell = input_nodes
    # The network already made the encoder that the pair finder needs.
    pairs = SparsePairIndexer("pairs", (positions, species, cell), dist_hard_max=3.0)

    # It can be given in both ways, and the default is one image.
    assert PairCacher("default", pairs).torch_module.n_images == 1
    assert PairCacher("direct", pairs, n_images=2).torch_module.n_images == 2
    assert PairCacher("nested", pairs, module_kwargs={"n_images": 2}).torch_module.n_images == 2


def test_failed_node_is_removed(neural_network_node):
    children = neural_network_node.children
    with pytest.raises(TypeError, match="not_a_setting"):
        targets.HEnergyNode("energy", neural_network_node, module_kwargs={"not_a_setting": 1})
    assert neural_network_node.children == children


def test_own_module_is_not_saved(neural_network_node, tmp_path):
    module = HEnergy(neural_network_node.torch_module.feature_sizes)
    node = targets.HEnergyNode("energy", neural_network_node, module=module)
    with pytest.raises(ValueError):
        savegraph([node.main_output], str(tmp_path / "graph.pt"))
