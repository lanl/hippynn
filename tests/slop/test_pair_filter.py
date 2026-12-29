import pytest
import torch

from hippynn.graphs import GraphModule, inputs
from hippynn.graphs.nodes.indexers import acquire_encoding_padding
from hippynn.graphs.nodes.pairs import PairFilter, PeriodicPairIndexer, SparsePairIndexer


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
    model = GraphModule([species, positions, cell], [filtered.out_pair_dist, short_pairs.pair_dist])
    filtered_dist, expected = model(*arrays)
    assert len(expected) > 0
    torch.testing.assert_close(filtered_dist.sort().values, expected.sort().values)
