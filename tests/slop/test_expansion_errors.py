import pytest

from hippynn.graphs import inputs
from hippynn.graphs.nodes import indexers, pairs
from hippynn.graphs.nodes.base import NodeNotFound


def test_error_from_expansion():
    """The error is the original one, without a chain, and a note names the node."""
    positions = inputs.PositionsNode(db_name="R")
    species = inputs.SpeciesNode(db_name="Z")
    cell = inputs.CellNode(db_name="cell")
    with pytest.raises(NodeNotFound) as info:
        pairs.PeriodicPairIndexer("pairs", (positions, species, cell), dist_hard_max=3.0)
    assert info.value.__context__ is None and info.value.__cause__ is None
    assert "Encoder" in str(info.value)
    notes = "\n".join(info.value.__notes__)
    assert "species_set" in notes and "PeriodicPairIndexer" in notes


def test_wrong_number_of_parents():
    species = inputs.SpeciesNode(db_name="Z")
    with pytest.raises(TypeError) as info:
        indexers.PaddingIndexer("padding", (species, species, species))
    assert info.value.__context__ is None and info.value.__cause__ is None
    assert "PaddingIndexer" in info.value.__notes__[0]
