import torch

from hippynn.layers.algebra import WeightedMAELoss, WeightedMSELoss


def test_batch_without_weights():
    # For example, no system of the batch has a label.
    for loss_func in WeightedMSELoss(), WeightedMAELoss():
        pred = torch.rand(4, 1, requires_grad=True)
        true = torch.rand(4, 1)
        loss = loss_func(pred, true, torch.zeros(4, 1, dtype=torch.bool))
        loss.backward()
        assert loss == 0
        assert (pred.grad == 0).all()
