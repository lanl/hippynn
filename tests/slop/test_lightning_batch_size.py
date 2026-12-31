"""Test that the batch size can change when training with pytorch lightning."""

import pytest

from hippynn.experiment.controllers import RaiseBatchSizeOnPlateau

pl = pytest.importorskip("pytorch_lightning")


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore")
def test_batch_size_is_raised(example_training_setup, tmp_path):
    from hippynn.experiment import HippynnLightningModule

    def fit(module, **kwargs):
        checkpoints = pl.callbacks.ModelCheckpoint(tmp_path, filename="{epoch}", save_top_k=-1)
        trainer = pl.Trainer(accelerator="cpu", max_epochs=-1, callbacks=[checkpoints], logger=False, enable_progress_bar=False)
        trainer.fit(module, datamodule=data, **kwargs)
        return trainer.train_dataloader.batch_size

    training_modules, database, setup_params = example_training_setup
    setup_params.device = "cpu"
    setup_params.batch_size = 8
    setup_params.max_epochs = 4
    # With a threshold of 1 no epoch counts as an improvement, so this acts after the first one.
    setup_params.scheduler = lambda optimizer: RaiseBatchSizeOnPlateau(optimizer, max_batch_size=16, patience=0, threshold=1.0)
    module, data = HippynnLightningModule.from_experiment_setup(training_modules, database, setup_params)
    assert fit(module) == 16

    # The scheduler of a loaded module must still control the batch size.
    checkpoint = tmp_path / "epoch=0.ckpt"
    loaded = HippynnLightningModule.load_from_checkpoint(checkpoint)
    assert loaded.controller.batch_size == 8
    data.batch_size = 8
    assert fit(loaded, ckpt_path=checkpoint) == 16
