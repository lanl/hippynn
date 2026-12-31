"""
Pairs in the padded form have the value of the nearest periodic image.
"""

import torch

from hippynn.graphs import Predictor, inputs
from hippynn.graphs.nodes.indexers import acquire_encoding_padding
from hippynn.graphs.nodes.pairs import SparsePairIndexer


def test_padded_distance_is_minimum_image():
    species, positions, cell = inputs.SpeciesNode(db_name="Z"), inputs.PositionsNode(db_name="R"), inputs.CellNode(db_name="C")
    acquire_encoding_padding(species, species_set=[0, 1])
    pairs = SparsePairIndexer("pairs", (positions, species, cell), dist_hard_max=12.0)
    predictor = Predictor([species, positions, cell], [pairs.pair_dist])

    torch.manual_seed(0)
    length = 5.0
    coordinates = length * torch.rand(2, 4, 3, dtype=torch.float64)
    cells = length * torch.eye(3, dtype=torch.float64).expand(2, 3, 3)
    padded = predictor(Z=torch.ones(2, 4, dtype=torch.long), R=coordinates, C=cells)[pairs.pair_dist]

    difference = coordinates.unsqueeze(2) - coordinates.unsqueeze(1)
    expected = (difference - length * torch.round(difference / length)).norm(dim=-1)
    expected += length * torch.eye(4, dtype=torch.float64)  # The nearest image of the atom itself.
    torch.testing.assert_close(padded.squeeze(-1), expected)
