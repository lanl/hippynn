import pytest
import torch

from hippynn.experiment.controllers import Controller, RaiseBatchSizeOnPlateau


@pytest.mark.parametrize("threshold_mode", ["rel", "abs"])
def test_threshold_mode(threshold_mode):
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    scheduler = RaiseBatchSizeOnPlateau(
        optimizer, max_batch_size=8, patience=0, threshold=0.1, threshold_mode=threshold_mode
    )
    controller = Controller(optimizer, scheduler, batch_size=2, max_epochs=10, stopping_key="Loss", quiet=True)
    scheduler.set_controller(controller)
    scheduler.step(1.0)
    assert controller.batch_size == 2
    scheduler.step(0.99)
    assert controller.batch_size == 4
