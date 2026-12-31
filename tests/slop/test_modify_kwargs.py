"""
Tests of settings that a parent expansion finds in the parents, with ``parent_expander.modify_kwargs_with_match``
and ``parent_expander.modify_kwargs``.
"""

import torch

from hippynn.graphs import inputs
from hippynn.graphs.nodes.base import AutoModule, ExpandParents, SingleNode


class Scale(torch.nn.Module):
    def __init__(self, factor, power):
        super().__init__()
        self.factor = factor
        self.power = power


class ScaleNode(ExpandParents, AutoModule, SingleNode):
    input_names = ("x",)
    auto_module_class = Scale
    auto_module_kwargs = "factor", "power"

    @parent_expander.modify_kwargs_with_match(inputs.PositionsNode)
    def find_factor(self, positions, **kwargs):
        kwargs.setdefault("factor", 2.0)
        return kwargs

    @parent_expander.modify_kwargs_with_match(inputs.PositionsNode)
    def find_power(self, positions, *, factor, **kwargs):
        # A later step gets the settings from the steps before it.
        kwargs.setdefault("power", factor + 1)
        return kwargs

    @parent_expander.modify_kwargs_with_match(inputs.SpeciesNode)
    def not_for_positions(self, species, **kwargs):
        raise AssertionError("This step is for other parents.")


def test_found_settings_reach_the_module():
    positions = inputs.PositionsNode(db_name="R")

    node = ScaleNode("scale", (positions,), db_name="scaled")

    assert node.torch_module.factor == 2.0
    assert node.torch_module.power == 3.0
    assert node.module_kwargs == {"factor": 2.0, "power": 3.0}

    # The parents and the other arguments of the node stay as they were.
    assert node.parents == (positions,)
    assert node.db_name == "scaled"


def test_settings_of_the_user_are_kept():
    positions = inputs.PositionsNode(db_name="R")
    module_kwargs = {"factor": 5.0}

    direct = ScaleNode("direct", (positions,), factor=5.0)
    in_dictionary = ScaleNode("in_dictionary", (positions,), module_kwargs=module_kwargs)

    assert direct.torch_module.factor == 5.0
    assert in_dictionary.torch_module.factor == 5.0

    # The dictionary of the user doesn't change.
    assert module_kwargs == {"factor": 5.0}


class CountedScaleNode(ExpandParents, AutoModule, SingleNode):
    input_names = NotImplemented
    auto_module_class = Scale
    auto_module_kwargs = "factor", "power"

    @parent_expander.modify_kwargs
    def count_parents(self, *parents, **kwargs):
        kwargs["factor"] = len(parents)
        return kwargs


def test_modify_kwargs_applies_to_any_parents():
    positions = inputs.PositionsNode(db_name="R")
    species = inputs.SpeciesNode(db_name="Z")

    one = CountedScaleNode("one", (positions,), power=1.0)
    two = CountedScaleNode("two", (species, positions), power=1.0)

    assert one.torch_module.factor == 1
    assert two.torch_module.factor == 2


def test_given_module_is_used():
    positions = inputs.PositionsNode(db_name="R")
    module = Scale(9.0, 1.0)

    node = ScaleNode("scale", (positions,), module=module)

    assert node.torch_module is module
