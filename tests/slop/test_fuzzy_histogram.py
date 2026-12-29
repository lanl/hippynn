import pytest
import torch

from hippynn.graphs import Predictor, inputs, networks, targets
from hippynn.graphs.nodes.indexers import FuzzyHistogrammer
from hippynn.layers.indexers import FuzzyHistogram


@pytest.mark.parametrize("shape", [(4,), (4, 1), (1,), (1, 1), (2, 4), (2, 4, 1)])
def test_histogram_shape(shape):
    histogram = FuzzyHistogram(length=5, vmin=0.0, vmax=1.0)
    result = histogram(torch.full(shape, 0.25))
    leading_shape = shape[:-1] if len(shape) > 1 and shape[-1] == 1 else shape
    assert result.shape == (*leading_shape, 5)
    assert (result.argmax(dim=-1) == 1).all()


def test_histogram_of_atom_values(network_parameters):
    species = inputs.SpeciesNode(db_name="Z")
    positions = inputs.PositionsNode(db_name="R")
    network = networks.Hipnn("HIPNN", (species, positions), module_kwargs=network_parameters)
    charges = targets.HChargeNode("charges", network).atom_charges
    histogram = FuzzyHistogrammer("histogram", (charges,), length=5, vmin=-100.0, vmax=100.0)

    predictor = Predictor([species, positions], [histogram])
    outputs = predictor(Z=torch.tensor([[1, 1, 1], [1, 1, 0]]), R=3 * torch.eye(3).expand(2, 3, 3))
    assert outputs[histogram].shape == (2, 3, 5)
