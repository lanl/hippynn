import numpy as np
import pytest
import torch

import hippynn
from hippynn.experiment import SetupParams, assemble_for_training
from hippynn.graphs import inputs, loss, networks, targets

pl = pytest.importorskip("pytorch_lightning")


@pytest.mark.filterwarnings("ignore")
def test_load_from_checkpoint(tmp_path, network_parameters):
    species = inputs.SpeciesNode(db_name="species")
    positions = inputs.PositionsNode(db_name="coordinates")
    network = networks.Hipnn("network", (species, positions), module_kwargs=network_parameters)
    mse = loss.MSELoss.of_node(targets.HEnergyNode("energy", network, db_name="energy"))
    training_modules, db_info = assemble_for_training(mse, {"MSE": mse})

    rng = np.random.default_rng(0)
    arrays = {
        "species": np.ones((12, 3), dtype=int),
        "coordinates": rng.normal(scale=2, size=(12, 3, 3)).astype("float32"),
        "energy": rng.normal(size=(12, 1)).astype("float32"),
    }
    database = hippynn.databases.Database(arrays, **db_info, seed=0, test_size=2, valid_size=2, quiet=True)
    setup_params = SetupParams(device="cpu", stopping_key="MSE", batch_size=4, max_epochs=1, learning_rate=1e-3)
    module, data = hippynn.experiment.HippynnLightningModule.from_experiment_setup(training_modules, database, setup_params)

    trainer = pl.Trainer(
        accelerator="cpu", devices=1, max_epochs=1, default_root_dir=tmp_path, enable_progress_bar=False, log_every_n_steps=1
    )
    trainer.fit(model=module, datamodule=data)

    checkpoint = trainer.checkpoint_callback.best_model_path
    loaded = hippynn.experiment.HippynnLightningModule.load_from_checkpoint(checkpoint)
    for expected, parameter in zip(module.model.parameters(), loaded.model.parameters(), strict=True):
        assert torch.equal(expected, parameter)
