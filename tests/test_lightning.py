"""Test the pytorch lightning trainer."""

import pytest
import torch

from conftest import ignore_sensitivity_warning, ignore_pin_memory_mps_warning

from hippynn.experiment import SetupParams
from hippynn.experiment.controllers import Controller, RaiseBatchSizeOnPlateau

pl = pytest.importorskip("pytorch_lightning")


@ignore_sensitivity_warning
@ignore_pin_memory_mps_warning
def test_raise_batch_size(example_training_setup, temporary_directory):
    """Training follows the controller's batch size, and resumes with it from a checkpoint."""
    from hippynn.experiment.lightning_trainer import HippynnLightningModule

    training_modules, database, _ = example_training_setup
    batch_sizes = []

    class RecordBatchSize(pl.Callback):
        def on_train_epoch_start(self, trainer, pl_module):
            batch_sizes.append(trainer.train_dataloader.batch_size)

    for max_epochs, checkpoint in [(2, None), (3, "last.ckpt")]:
        optimizer = torch.optim.Adam(training_modules.model.parameters(), lr=0.001)
        # With this threshold, no epoch is an improvement.
        scheduler = RaiseBatchSizeOnPlateau(optimizer, max_batch_size=4, patience=0, threshold=1.0)
        controller = Controller(optimizer, scheduler, batch_size=1, max_epochs=3, stopping_key="val")
        setup_params = SetupParams(controller=controller, device="cpu")
        module, datamodule = HippynnLightningModule.from_experiment_setup(training_modules, database, setup_params)
        trainer = pl.Trainer(max_epochs=max_epochs, accelerator="cpu", devices=1, logger=False, callbacks=[RecordBatchSize()])
        trainer.fit(module, datamodule=datamodule, ckpt_path=checkpoint, weights_only=False)
        trainer.save_checkpoint("last.ckpt")

    assert batch_sizes == [1, 2, 4]
