"""Test the pytorch lightning trainer."""

import copy

import pytest
import torch

from conftest import ignore_pin_memory_mps_warning, ignore_sensitivity_warning

pl = pytest.importorskip("pytorch_lightning")

# Pytest applies the marks in this variable to all tests of the file.
pytestmark = [
    pytest.mark.slow,
    ignore_pin_memory_mps_warning,
    ignore_sensitivity_warning,
    pytest.mark.filterwarnings("ignore:PytorchLightning hippynn trainer is still experimental"),
    pytest.mark.filterwarnings("ignore:.*does not have many workers"),
    pytest.mark.filterwarnings("ignore:GPU available but not used"),
    pytest.mark.filterwarnings("ignore:Checkpoint directory .* exists and is not empty"),
    pytest.mark.filterwarnings("ignore:.*treespec, LeafSpec.*is deprecated"),
]


@pytest.fixture
def training(energy_node, example_database):
    """
    Lightning module and its data, with some frozen weights and a loss that uses the parameters of the network.
    """
    from hippynn.experiment import HippynnLightningModule, SetupParams, assemble_for_training
    from hippynn.graphs import loss

    error = loss.MSELoss.of_node(energy_node)
    train_loss = error + 1e-2 * loss.l2reg(energy_node.parents[0])
    training_modules, db_info = assemble_for_training(train_loss, {"Error": error, "Loss": train_loss})
    energy_node.torch_module.layers[0].weight.requires_grad_(False)

    example_database.arr_dict["T"] = torch.randn(len(example_database), 1)
    example_database.inputs, example_database.targets = db_info["inputs"], db_info["targets"]
    example_database.make_trainvalidtest_split(test_size=0.2, valid_size=0.2)

    setup_params = SetupParams(
        device="cpu",
        stopping_key="Loss",
        learning_rate=1e-2,
        scheduler=lambda optimizer: torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.5),
        batch_size=50,  # All data in one batch, so that shuffling doesn't change the results.
        max_epochs=4,
    )
    return HippynnLightningModule.from_experiment_setup(training_modules, example_database, setup_params)


def fit(module, data, directory, **kwargs):
    """
    Train, and save a checkpoint for each epoch.
    """
    trainer = pl.Trainer(
        accelerator="cpu",
        max_epochs=-1,  # The controller of the module decides when to stop.
        callbacks=[pl.callbacks.ModelCheckpoint(directory, filename="{epoch}", save_top_k=-1)],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, datamodule=data, **kwargs)


def test_continue_from_checkpoint(training, tmp_path):
    module, data = training
    rebuilt = copy.deepcopy(module)  # As from running the same script again.
    fit(module, data, tmp_path)
    expected = module.metric_tracker.epoch_metric_values
    assert len(expected) == 4

    checkpoint = tmp_path / "epoch=1.ckpt"
    loaded = type(module).load_from_checkpoint(checkpoint)
    for continued in loaded, rebuilt:
        fit(continued, data, tmp_path, ckpt_path=checkpoint)
        torch.testing.assert_close(continued.metric_tracker.epoch_metric_values, expected, rtol=1e-4, atol=1e-5)


def test_loaded_module_gives_same_results(training, tmp_path):
    module, data = training
    fit(module, data, tmp_path)
    loaded = type(module).load_from_checkpoint(tmp_path / "epoch=3.ckpt")

    inputs = next(iter(data.test_dataloader()))[: module.n_inputs]
    torch.testing.assert_close(loaded.model(*inputs), module.model(*inputs))
    assert [p.requires_grad for p in loaded.parameters()] == [p.requires_grad for p in module.parameters()]
