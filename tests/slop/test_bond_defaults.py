"""
HBondNode takes the settings that aren't given from the network.
"""

import pytest
import torch

import hippynn
from hippynn.graphs import targets
from hippynn.layers.targets import HBondSymmetric

from conftest import ignore_registry_mismatch_warning, ignore_sensitivity_warning

NETWORK_SETTINGS = {"n_sensitivities": 20, "dist_soft_min": 1.25, "dist_soft_max": 7, "dist_hard_max": 7.5}


def build(network, settings, **kwargs):
    torch.manual_seed(0)
    return targets.HBondNode("bonds", network, module_kwargs=settings, **kwargs)


def bonds_of(node, input_nodes, example_box):
    # In double precision, because with several threads the rounding is different each time.
    graph = hippynn.graphs.GraphModule(input_nodes, [node.bonds]).double()
    arrays = [example_box[n.db_name] for n in input_nodes]
    return graph(*(a.double() if a.is_floating_point() else a for a in arrays))[0]


@ignore_sensitivity_warning
@pytest.mark.parametrize(
    "given", [None, {"symmetric": True}, {"dist_soft_max": 3.0}, {"n_sensitivities": 6, "dist_hard_max": 5.0}]
)
def test_settings_come_from_network_unless_given(neural_network_node, input_nodes, example_box, given):
    short = build(neural_network_node, given)
    explicit = build(neural_network_node, NETWORK_SETTINGS | (given or {}))

    assert short.module_kwargs == explicit.module_kwargs
    assert short.torch_module.sensitivity.hard_max_dist == explicit.torch_module.sensitivity.hard_max_dist
    result = bonds_of(short, input_nodes, example_box)
    assert result.abs().max() > 0
    torch.testing.assert_close(result, bonds_of(explicit, input_nodes, example_box))


@ignore_sensitivity_warning
@ignore_registry_mismatch_warning
def test_settings_are_saved(neural_network_node, input_nodes, example_box, tmp_path):
    node = build(neural_network_node, {"symmetric": True, "dist_hard_max": 5.0})
    expected = bonds_of(node, input_nodes, example_box)

    hippynn.savegraph([*input_nodes, node], str(tmp_path / "bonds.pt"))
    *new_inputs, new_node = hippynn.loadgraph(str(tmp_path / "bonds.pt"))

    assert new_node.module_kwargs == node.module_kwargs
    torch.testing.assert_close(bonds_of(new_node, new_inputs, example_box), expected)


def test_given_dict_is_not_changed(neural_network_node):
    settings = {"symmetric": True}
    build(neural_network_node, settings)
    assert settings == {"symmetric": True}


def test_given_module_is_kept(neural_network_node):
    module = HBondSymmetric(neural_network_node.torch_module.feature_sizes, 4, 0.8, 3.0, 3.5)
    node = build(neural_network_node, None, module=module)
    assert node.torch_module is module


def test_old_attribute_name(neural_network_node):
    module = build(neural_network_node, None).torch_module
    with pytest.warns(DeprecationWarning, match="n_sensitivities"):
        assert module.n_dist == NETWORK_SETTINGS["n_sensitivities"]


def test_network_without_settings(neural_network_node):
    # Such as the networks of other packages.
    for name in "n_sensitivities", "dist_soft_min", "dist_soft_max":
        delattr(neural_network_node.torch_module, name)

    with pytest.raises(TypeError, match="n_sensitivities.*dist_soft_min.*dist_soft_max"):
        build(neural_network_node, None)

    given = {"n_sensitivities": 6, "dist_soft_min": 1.0, "dist_soft_max": 5.0}
    assert build(neural_network_node, given).torch_module.sensitivity.hard_max_dist == NETWORK_SETTINGS["dist_hard_max"]
