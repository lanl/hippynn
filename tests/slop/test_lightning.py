"""Test the pytorch lightning trainer."""

import copy

import pytest
import torch

from conftest import ignore_sensitivity_warning

pl = pytest.importorskip("pytorch_lightning")


@pytest.fixture
def lightning_setup(energy_node, example_database, temporary_directory):
    """Function to create a lightning module and data module using a given type of scheduler."""
    from hippynn.experiment import HippynnLightningModule, SetupParams, assemble_for_training
    from hippynn.experiment.controllers import PatienceController, RaiseBatchSizeOnPlateau
    from hippynn.graphs import loss
    from torch.optim.lr_scheduler import ExponentialLR, ReduceLROnPlateau

    error = loss.MSELoss.of_node(energy_node)
    train_loss = error + 1e-3 * loss.l2reg(energy_node.parents[0])
    training_modules, db_info = assemble_for_training(train_loss, {"Error": error, "Loss": train_loss})

    example_database.arr_dict["T"] = torch.randn(len(example_database.arr_dict["species"]), 1)
    example_database.inputs, example_database.targets = db_info["inputs"], db_info["targets"]
    example_database.make_trainvalidtest_split(test_size=0.2, valid_size=0.2)

    energy_node.torch_module.layers[0].weight.requires_grad_(False)
    optimizer = torch.optim.Adam([p for p in training_modules.model.parameters() if p.requires_grad], lr=1e-2)

    def setup(scheduler_type):
        scheduler = {
            "plateau": lambda: ReduceLROnPlateau(optimizer, patience=0, threshold=0.5),
            "batch_size": lambda: RaiseBatchSizeOnPlateau(optimizer, max_batch_size=16, patience=0, threshold=0.5),
            "exponential": lambda: ExponentialLR(optimizer, 0.5),
        }[scheduler_type]()
        controller = PatienceController(
            optimizer=optimizer,
            scheduler=scheduler,
            batch_size=8,
            max_epochs=5,
            stopping_key="Loss",
            termination_patience=10,
        )
        return HippynnLightningModule.from_experiment_setup(
            training_modules, example_database, SetupParams(controller=controller)
        )

    return setup


def fit(module, data, directory, **kwargs):
    callback = pl.callbacks.ModelCheckpoint(dirpath=directory, filename="{epoch}", save_top_k=-1)
    trainer = pl.Trainer(
        accelerator="cpu", devices=1, max_epochs=-1, callbacks=[callback], logger=False, enable_progress_bar=False
    )
    torch.manual_seed(0)
    trainer.fit(module, datamodule=data, **kwargs)
    return module.metric_tracker.epoch_metric_values


@ignore_sensitivity_warning
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("scheduler_type", ["plateau", "batch_size", "exponential"])
def test_continue_from_checkpoint(lightning_setup, scheduler_type):
    """A loaded module continues in the same way as the original script does when it is given the checkpoint."""
    from hippynn.experiment import HippynnLightningModule

    module, data = lightning_setup(scheduler_type)
    new = copy.deepcopy(module)
    first = fit(module, data, "first")
    metrics = fit(new, copy.deepcopy(data), "second", ckpt_path="first/epoch=2.ckpt")

    assert len(metrics) == len(first) == 5
    assert metrics[:3] == first[:3]
    assert new.controller.current_epoch == module.controller.current_epoch

    loaded = HippynnLightningModule.load_from_checkpoint("first/epoch=2.ckpt")
    assert type(loaded.controller) is type(module.controller)
    for found, expected in zip(loaded.parameters(), new.parameters(), strict=True):
        assert found.requires_grad == expected.requires_grad

    assert fit(loaded, copy.deepcopy(data), "third", ckpt_path="first/epoch=2.ckpt") == metrics
    assert loaded.controller.batch_size == new.controller.batch_size
    assert loaded.optimizer_list[0].param_groups[0]["lr"] == new.optimizer_list[0].param_groups[0]["lr"]


@ignore_sensitivity_warning
@pytest.mark.filterwarnings("ignore")
def test_load_model_from_checkpoint(lightning_setup):
    """The loaded module has the same model and losses as the one which was saved."""
    from hippynn.experiment import HippynnLightningModule

    module, data = lightning_setup("exponential")
    fit(module, data, "first")
    restored = HippynnLightningModule.load_from_checkpoint("first/epoch=4.ckpt")

    batch = next(iter(data.test_dataloader()))
    outputs = module.model(*batch[: module.n_inputs])
    for found, expected in zip(restored.model(*batch[: module.n_inputs]), outputs, strict=True):
        assert torch.equal(found, expected)
    losses = [m.loss(*outputs, *batch[-module.n_targets :])[0] for m in (restored, module)]
    assert torch.equal(*losses)

    trainer = pl.Trainer(accelerator="cpu", devices=1, logger=False, enable_progress_bar=False)
    results = [trainer.test(m, datamodule=data, verbose=False)[0] for m in (restored, module)]
    assert results[0] == results[1]
