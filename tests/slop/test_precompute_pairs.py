import numpy as np
import pytest
import torch

import hippynn
from hippynn.experiment import assemble_for_training
from hippynn.experiment.assembly import precompute_pairs
from hippynn.graphs import inputs, loss, networks, targets
from hippynn.graphs.nodes import pairs
from hippynn.graphs.nodes.indexers import acquire_encoding_padding


@pytest.fixture
def periodic_database():
    rng = np.random.default_rng(0)
    # The cells are smaller than the cutoff, so that atoms pair with several images.
    # Some atoms are outside of the cell.
    arrays = {
        "species": np.array([[1, 1, 1], [1, 1, 0]] * 4),
        "coordinates": rng.uniform(-3, 6, size=(8, 3, 3)).astype("float32"),
        "cell": np.tile(4 * np.eye(3, dtype="float32"), (8, 1, 1)),
        "energy": rng.normal(size=(8, 1)).astype("float32"),
    }
    names = ["species", "coordinates", "cell"]
    return hippynn.databases.Database(arrays, names, ["energy"], seed=0, test_size=2, valid_size=2, quiet=True)


@pytest.mark.filterwarnings("ignore:.*underneath sensitivity range*.")
@pytest.mark.parametrize(
    "pair_class",
    [pairs.SparsePairIndexer, pairs.PeriodicPairIndexer, pairs.DynamicPeriodicPairs, pairs.NumpyDynamicPairs],
)
def test_cached_pairs_give_same_energy(pair_class, periodic_database, network_parameters):
    species = inputs.SpeciesNode(db_name="species")
    positions = inputs.PositionsNode(db_name="coordinates")
    cell = inputs.CellNode(db_name="cell")
    encoder, padding = acquire_encoding_padding(species, species_set=[0, 1])
    pairfinder = pair_class("pairs", (positions, species, cell), dist_hard_max=network_parameters["dist_hard_max"])
    network = networks.HipnnVec("network", (padding, pairfinder), module_kwargs=network_parameters)
    energy = targets.HEnergyNode("energy", network, db_name="energy")
    mse = loss.MSELoss.of_node(energy)

    def predict(model):
        split = periodic_database.splits["train"]
        with torch.no_grad():
            return model(*(split[node.db_name] for node in model.input_nodes))[0]

    model = assemble_for_training(mse, {"MSE": mse})[0].model
    expected = predict(model)
    precompute_pairs(model, periodic_database, batch_size=3, device="cpu", n_images=5)

    model = assemble_for_training(mse, {"MSE": mse})[0].model
    assert any(isinstance(node, inputs.PairIndices) for node in model.input_nodes)
    torch.testing.assert_close(predict(model), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.slow
def test_cached_pairs_with_workers(periodic_database, network_parameters):
    species = inputs.SpeciesNode(db_name="species")
    positions = inputs.PositionsNode(db_name="coordinates")
    cell = inputs.CellNode(db_name="cell")
    network = networks.Hipnn("network", (species, positions, cell), periodic=True, module_kwargs=network_parameters)
    mse = loss.MSELoss.of_node(targets.HEnergyNode("energy", network, db_name="energy"))
    model = assemble_for_training(mse, {"MSE": mse})[0].model
    precompute_pairs(model, periodic_database, device="cpu", n_images=5)
    periodic_database.inputs = assemble_for_training(mse, {"MSE": mse})[1]["inputs"]
    periodic_database.pin_memory = False

    expected = list(periodic_database.make_generator("train", "eval", batch_size=2))
    assert any(array.is_sparse for array in expected[0])
    periodic_database.num_workers = 2
    torch.testing.assert_close(list(periodic_database.make_generator("train", "eval", batch_size=2)), expected)


def test_too_few_images(periodic_database, network_parameters):
    species = inputs.SpeciesNode(db_name="species")
    positions = inputs.PositionsNode(db_name="coordinates")
    cell = inputs.CellNode(db_name="cell")
    network = networks.Hipnn("network", (species, positions, cell), periodic=True, module_kwargs=network_parameters)
    mse = loss.MSELoss.of_node(targets.HEnergyNode("energy", network, db_name="energy"))
    model = assemble_for_training(mse, {"MSE": mse})[0].model
    with pytest.raises(ValueError, match="n_images"):
        precompute_pairs(model, periodic_database, device="cpu", n_images=0)
