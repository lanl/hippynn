import pytest

from hippynn.graphs import inputs, networks
from hippynn.graphs.nodes.pairs import DynamicPeriodicPairs, PairIndexer, PeriodicPairIndexer


@pytest.fixture
def periodic_inputs():
    return inputs.SpeciesNode(db_name="Z"), inputs.PositionsNode(db_name="R"), inputs.CellNode(db_name="C")


@pytest.mark.parametrize("pair_class", [PeriodicPairIndexer, DynamicPeriodicPairs])
def test_network_builds_given_pair_finder(periodic_inputs, network_parameters, pair_class):
    network = networks.Hipnn("HIPNN", periodic_inputs, periodic=pair_class, module_kwargs=network_parameters)
    assert type(network.find_unique_relative(PairIndexer)) is pair_class


def test_network_uses_given_pair_finder(periodic_inputs, network_parameters):
    species, positions, cell = periodic_inputs
    first = networks.Hipnn("first", periodic_inputs, periodic=True, module_kwargs=dict(network_parameters))
    pairs = first.find_unique_relative(PairIndexer)
    second = networks.Hipnn("second", periodic_inputs, periodic=pairs, module_kwargs=dict(network_parameters))
    assert second.pair_dist is pairs.pair_dist
