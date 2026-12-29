import pytest
import torch

from hippynn.graphs import GraphModule, IdxType, Predictor, inputs
from hippynn.graphs.indextypes import db_form
from hippynn.graphs.nodes.base import ValueNode
from hippynn.graphs.nodes.indexers import OneHotEncoder, PaddingIndexer
from hippynn.graphs.nodes.pairs import OpenPairIndexer, PeriodicPairIndexer

SPECIES = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 1, 1], [1, 0, 0]])


@pytest.fixture
def pair_graph():
    species = inputs.SpeciesNode(db_name="Z")
    positions = inputs.PositionsNode(db_name="R")
    encoder = OneHotEncoder("encoder", (species,), species_set=[0, 1])
    PaddingIndexer("padding", (encoder,))
    pairs = OpenPairIndexer("pairs", (positions, species), dist_hard_max=10.0)
    return species, positions, pairs


@pytest.mark.parametrize("batch_size", [None, 2])
def test_pairs_without_padding(pair_graph, batch_size):
    species, positions, pairs = pair_graph
    coordinates = torch.rand(4, 3, 3)
    distances = pairs.pair_dist

    outputs = [distances, db_form(distances)]
    out = Predictor([species, positions], outputs, keep_index_states=True)(Z=SPECIES, R=coordinates, batch_size=batch_size)

    padded = out[db_form(distances)]
    assert padded.shape[:3] == (4, 3, 3)
    assert out[distances].shape[0] == 6 + 2 + 6 + 0
    assert torch.equal(out[distances].flatten().sort().values, padded[padded > 0].sort().values)
    assert distances.index_state is IdxType.Pairs


@pytest.mark.parametrize("use_name", [True, False])
def test_list_of_outputs(pair_graph, use_name):
    species, positions, pairs = pair_graph
    kept = pairs.pair_dist.name if use_name else pairs.pair_dist
    predictor = Predictor([species, positions], [pairs.pair_dist, pairs.pair_coord], keep_index_states=[kept])
    out = predictor(Z=SPECIES, R=torch.rand(4, 3, 3))
    assert out[pairs.pair_dist].shape[0] == 14
    assert out[pairs.pair_coord].shape == (4, 3, 3, 3)


def test_from_graph(pair_graph):
    species, positions, pairs = pair_graph
    graph = GraphModule([species, positions], [db_form(pairs.pair_coord)])
    predictor = Predictor.from_graph(graph, additional_outputs=[pairs.pair_dist], keep_index_states=[pairs.pair_dist])
    out = predictor(Z=SPECIES, R=torch.rand(4, 3, 3))
    assert out[pairs.pair_dist].shape[0] == 14


def test_kept_node_must_be_output(pair_graph):
    species, positions, pairs = pair_graph
    with pytest.raises(ValueError, match="not an output"):
        Predictor([species, positions], [pairs.pair_dist], keep_index_states=[pairs.pair_coord])


def test_add_output_without_padding(pair_graph):
    species, positions, pairs = pair_graph
    predictor = Predictor([species, positions], [pairs.pair_dist])
    predictor.add_output(pairs.pair_coord, keep_index_state=True)
    out = predictor(Z=SPECIES, R=torch.rand(4, 3, 3))
    assert out[pairs.pair_dist].shape[:3] == (4, 3, 3)
    assert out[pairs.pair_coord].shape == (14, 3)


def test_add_output_and_single_prediction(pair_graph):
    species, positions, pairs = pair_graph
    predictor = Predictor([species, positions], [pairs.pair_dist], keep_index_states=True)
    predictor.add_output(pairs.pair_coord)
    out = predictor(Z=SPECIES[1], R=torch.rand(3, 3), single_prediction=True)
    assert out[pairs.pair_dist].shape[0] == 2
    assert out[pairs.pair_coord].shape == (2, 3)


@pytest.mark.parametrize("keep_index_states", [True, False])
def test_scalars(pair_graph, keep_index_states):
    species, positions, pairs = pair_graph
    scalar = ValueNode(2.0) * ValueNode(3.0)
    predictor = Predictor([species, positions], [pairs.pair_dist, scalar], keep_index_states=keep_index_states)
    values = dict(Z=SPECIES, R=torch.rand(4, 3, 3))
    assert predictor(**values)[scalar].tolist() == 6.0
    assert predictor(**values, batch_size=2)[scalar].tolist() == [6.0, 6.0]


def test_python_scalar(pair_graph):
    species, positions, pairs = pair_graph
    number = ValueNode(5, convert=False)
    out = Predictor([species, positions], [pairs.pair_dist, number])(Z=SPECIES, R=torch.rand(4, 3, 3))
    assert out[number] == 5


def test_periodic_images():
    species, positions, cell = inputs.SpeciesNode(db_name="Z"), inputs.PositionsNode(db_name="R"), inputs.CellNode(db_name="C")
    encoder = OneHotEncoder("encoder", (species,), species_set=[0, 1])
    PaddingIndexer("padding", (encoder,))
    pairs = PeriodicPairIndexer("pairs", (positions, species, cell), dist_hard_max=2.0)
    predictor = Predictor([species, positions, cell], [pairs.pair_dist], keep_index_states=True)
    # One atom, where the closest images are at a distance of 1.5, and the next at 1.5 * sqrt(2) > 2
    out = predictor(Z=torch.ones(1, 1, dtype=torch.int64), R=torch.zeros(1, 1, 3), C=1.5 * torch.eye(3)[None])
    assert torch.allclose(out[pairs.pair_dist], torch.full((6,), 1.5))
