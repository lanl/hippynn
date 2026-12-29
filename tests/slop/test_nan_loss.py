import copy

import torch
import pytest
from conftest import ignore_sensitivity_warning, ignore_pin_memory_mps_warning
from hippynn.experiment.routines import setup_and_train


class SAM(torch.optim.Adam):
    """Minimal optimizer with the two-step interface, which is recognized by its name."""

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        for p in self.param_groups[0]["params"]:
            if p.grad is not None:
                self.state[p]["shift"] = 0.01 * p.grad
                p.add_(self.state[p]["shift"])
        self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for p in self.param_groups[0]["params"]:
            if "shift" in self.state[p]:
                p.sub_(self.state[p].pop("shift"))
        self.step()
        self.zero_grad()


def one_batch(database):
    batch = next(iter(database.make_generator("train", "eval", batch_size=5)))
    n = len(database.inputs)
    return batch[:n], batch[n:]


@ignore_sensitivity_warning
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
@pytest.mark.parametrize("optimizer_cls", [torch.optim.Adam, SAM, torch.optim.LBFGS])
def test_nan_loss_raises_before_step(example_training_setup, optimizer_cls, value):
    from hippynn.experiment.step_functions import get_step_function

    (model, loss, _), database, _ = example_training_setup
    inputs, targets = one_batch(database)
    optimizer = optimizer_cls([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    step = get_step_function(optimizer)

    # An ordinary step first, so that the optimizer has a state.
    before = copy.deepcopy(model.state_dict())
    step(optimizer, model, loss, inputs, targets)
    assert any(not torch.equal(v, before[k]) for k, v in model.state_dict().items())

    before = copy.deepcopy((model.state_dict(), optimizer.state_dict()))
    bad_targets = [t.clone() for t in targets]
    bad_targets[0][2] = value
    with pytest.raises(FloatingPointError, match="loss is NaN or infinite") as info:
        step(optimizer, model, loss, inputs, bad_targets)
    assert loss.input_nodes[-1].name in str(info.value)
    torch.testing.assert_close((model.state_dict(), optimizer.state_dict()), before, rtol=0, atol=0)


@ignore_sensitivity_warning
def test_nan_loss_names_parameters(example_training_setup):
    from hippynn.experiment.step_functions import standard_step_fn

    (model, loss, _), database, _ = example_training_setup
    inputs, targets = one_batch(database)
    name, param = next((n, p) for n, p in model.named_parameters() if p.requires_grad and n.endswith("weight"))
    optimizer = torch.optim.Adam(model.parameters())
    with torch.no_grad():
        param.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match=f"model parameters: .*{name}"):
        standard_step_fn(optimizer, model, loss, inputs, targets)


@ignore_sensitivity_warning
@ignore_pin_memory_mps_warning
def test_nan_loss_stops_training(example_training_setup, temporary_directory):
    training_modules, database, setup_params = example_training_setup
    database.splits["train"][database.targets[0]][:] = float("nan")
    with pytest.raises(FloatingPointError) as info:
        setup_and_train(training_modules=training_modules, database=database, setup_params=setup_params)
    assert "epoch 0" in info.value.__notes__[0]
