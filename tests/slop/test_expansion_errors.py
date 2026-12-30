import pytest

from hippynn.graphs import inputs
from hippynn.graphs.nodes import indexers, pairs
from hippynn.graphs.nodes.base import NodeNotFound


def test_error_from_expansion():
    """The error says what to do, the original one says what is missing, and a note names the node."""
    positions = inputs.PositionsNode(db_name="R")
    species = inputs.SpeciesNode(db_name="Z")
    cell = inputs.CellNode(db_name="cell")
    with pytest.raises(ValueError, match="species_set") as info:
        pairs.PeriodicPairIndexer("pairs", (positions, species, cell), dist_hard_max=3.0)
    assert isinstance(info.value.__cause__, NodeNotFound) and "Encoder" in str(info.value.__cause__)
    assert any("PeriodicPairIndexer" in note for note in info.value.__notes__)


def test_wrong_number_of_parents():
    species = inputs.SpeciesNode(db_name="Z")
    with pytest.raises(TypeError) as info:
        indexers.PaddingIndexer("padding", (species, species, species))
    assert info.value.__context__ is None and info.value.__cause__ is None
    assert "PaddingIndexer" in info.value.__notes__[0]
