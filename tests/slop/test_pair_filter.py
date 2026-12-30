import pytest
import torch

from hippynn.graphs import GraphModule, IdxType, inputs, networks
from hippynn.graphs.nodes.indexers import acquire_encoding_padding
from hippynn.graphs.nodes.pairs import OpenPairIndexer, PairFilter, PeriodicPairIndexer, SparsePairIndexer


@pytest.mark.parametrize("pair_class", [SparsePairIndexer, PeriodicPairIndexer])
def test_filter_periodic_pairs(pair_class):
    species = inputs.SpeciesNode(db_name="species")
    positions = inputs.PositionsNode(db_name="coordinates")
    cell = inputs.CellNode(db_name="cell")
    acquire_encoding_padding(species, species_set=[0, 1])
    long_pairs = pair_class("long", (positions, species, cell), dist_hard_max=6.0)
    short_pairs = pair_class("short", (positions, species, cell), dist_hard_max=3.0)
    filtered = PairFilter("filtered", long_pairs, dist_hard_max=3.0)

    torch.manual_seed(0)
    arrays = torch.ones(2, 4, dtype=torch.long), 5 * torch.rand(2, 4, 3), 5 * torch.eye(3).expand(2, 3, 3)
    model = GraphModule([species, positions, cell], [filtered.pair_dist, short_pairs.pair_dist])
    filtered_dist, expected = model(*arrays)
    assert len(expected) > 0
    torch.testing.assert_close(filtered_dist.sort().values, expected.sort().values)


def test_filter_separate_nodes():
    # The LAMMPS interface gives the four tensors directly, and not a pair finder.
    names = "pair_dist", "pair_first", "pair_second", "pair_coord"
    nodes = [inputs.InputNode(name, index_state=IdxType.Pairs) for name in names]
    filtered = PairFilter("filtered", nodes, dist_hard_max=3.0)

    pair_coord = torch.tensor([[1.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 2.0]])
    arrays = pair_coord.norm(dim=1), torch.tensor([0, 1, 2]), torch.tensor([1, 2, 0]), pair_coord
    outputs = [filtered.pair_dist, filtered.pair_first, filtered.pair_second, filtered.pair_coord]
    for value, array in zip(GraphModule(nodes, outputs)(*arrays), arrays, strict=True):
        torch.testing.assert_close(value, array[[0, 2]])


def test_network_on_filtered_pairs(network_parameters):
    species = inputs.SpeciesNode(db_name="Z")
    positions = inputs.PositionsNode(db_name="R")
    encoder, padding = acquire_encoding_padding(species, species_set=network_parameters["possible_species"])
    cutoff = network_parameters["dist_hard_max"]
    long_pairs = OpenPairIndexer("long", (positions, encoder, padding), dist_hard_max=2 * cutoff)
    short_pairs = OpenPairIndexer("short", (positions, encoder, padding), dist_hard_max=cutoff)
    filtered = PairFilter("filtered", long_pairs, dist_hard_max=cutoff)

    on_short = networks.Hipnn("short_net", (padding, short_pairs), module_kwargs=dict(network_parameters))
    on_filtered = networks.Hipnn("filtered_net", (padding, filtered), module=on_short.torch_module)

    torch.manual_seed(0)
    arrays = torch.ones(2, 6, dtype=torch.long), 2 * cutoff * torch.rand(2, 6, 3)
    model = GraphModule([species, positions], [on_filtered.feature_nodes[-1], on_short.feature_nodes[-1]])
    value, expected = model(*arrays)
    torch.testing.assert_close(value, expected)
