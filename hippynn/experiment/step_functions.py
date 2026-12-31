"""
This file implements various stepping protocols used by different optimizer APIs.

In particular:
    - The "standard" step function which only requires that backwards has been called.
    - The "closure" step function for when line search is required (currently only active on LBFGS)
    - The "two step" style of Sharpness Aware Minimization algorithms

The main output function here is `get_step_function(optimizer)-> callable`.

The various step functions are provided as classes that act with staticmethods.
This is to provide for the possibility of extension, for example, to schemes with
stepping schemes that require additional state, or for the possibility to specifiy
the step function explicitly within the controller.

The step functions raise an error if the loss is NaN or infinite, before the optimizer uses its gradient.
"""

import torch
from torch.optim import Optimizer, LBFGS


def is_finite(value):
    if isinstance(value, (tuple, list)):
        return all(is_finite(v) for v in value)
    return not torch.is_tensor(value) or bool(value.isfinite().all())


def diagnose_loss(model, loss, batch_inputs, batch_model_outputs, batch_targets):
    """
    Find where a training loss which is NaN or infinite comes from, and raise a FloatingPointError that says so.
    """
    # The modules may be wrapped, for instance in DataParallel.
    model, loss = (getattr(m, "module", m) for m in (model, loss))
    parameters = [name for name, p in model.named_parameters() if not is_finite(p)]
    inputs = [node.name for node, value in zip(model.input_nodes, batch_inputs, strict=True) if not is_finite(value)]

    # Evaluate the loss again, to find the nodes which are not finite although all of their parents are.
    computed = dict(zip(loss.input_nodes, (*batch_model_outputs, *batch_targets), strict=True))
    in_loss = [node.name for node, value in computed.items() if not is_finite(value)]
    for node in loss.forward_output_list:
        parents = [computed[p] for p in node.parents]
        computed[node] = loss.get_module(node)(*parents)
        if is_finite(parents) and not is_finite(computed[node]):
            in_loss.append(node.name)

    message = "The training loss is NaN or infinite."
    for where, names in (("model parameters", parameters), ("model inputs", inputs), ("loss, first at", in_loss)):
        if names:
            message += f"\nNot finite in the {where}: {', '.join(names)}"
    raise FloatingPointError(message)


def standard_step_fn(optimizer, model, loss, batch_inputs, batch_targets):
    optimizer.zero_grad(set_to_none=True)
    batch_model_outputs = model(*batch_inputs)

    # The extra .mean call here deals with an edge case for multi-GPU DataParallel with scalar outputs
    batch_train_loss = loss(*batch_model_outputs, *batch_targets)[0].mean()

    # The check makes the CPU wait for the GPU. In our timings, this cost less here than after the backward pass.
    if not batch_train_loss.isfinite():
        diagnose_loss(model, loss, batch_inputs, batch_model_outputs, batch_targets)
    batch_train_loss.backward()
    optimizer.step()
    return batch_model_outputs


def twostep_step_fn(optimizer, model, loss, batch_inputs, batch_targets):
    # Step function for SAM algorithm.
    optimizer.zero_grad(set_to_none=True)

    batch_model_outputs = model(*batch_inputs)
    batch_train_loss = loss(*batch_model_outputs, *batch_targets)[0].mean()
    if not batch_train_loss.isfinite():
        diagnose_loss(model, loss, batch_inputs, batch_model_outputs, batch_targets)
    batch_train_loss.backward()
    optimizer.first_step(zero_grad=True)

    batch_model_outputs_2 = model(*batch_inputs)
    batch_train_loss_2 = loss(*batch_model_outputs_2, *batch_targets)[0].mean()
    if not batch_train_loss_2.isfinite():
        diagnose_loss(model, loss, batch_inputs, batch_model_outputs_2, batch_targets)
    batch_train_loss_2.backward()
    optimizer.second_step(zero_grad=True)
    return batch_model_outputs


def closure_step_fn(optimizer, model, loss, batch_inputs, batch_targets):
    return_outputs = None

    def closure():
        nonlocal return_outputs
        optimizer.zero_grad(set_to_none=True)
        batch_model_outputs = model(*batch_inputs)
        batch_train_loss = loss(*batch_model_outputs, *batch_targets)[0].mean()
        if return_outputs is None:
            return_outputs = batch_model_outputs
            # Later evaluations can be part of a line search, which recovers from steps that are too large.
            if not batch_train_loss.isfinite():
                diagnose_loss(model, loss, batch_inputs, batch_model_outputs, batch_targets)
        batch_train_loss.backward()
        return batch_train_loss

    optimizer.step(closure)
    return return_outputs


# Note: The staticmethod version here can be re-written using class parameters
# and __init_subclass, but will they always be staticmethods?
class StepFn:
    step = NotImplemented

    def __call__(self, *args, **kwargs):
        return self.step(*args, **kwargs)


class StandardStep(StepFn):
    step = staticmethod(standard_step_fn)


class TwoStep(StepFn):
    step = staticmethod(twostep_step_fn)


class ClosureStep(StepFn):
    step = staticmethod(closure_step_fn)


def get_step_function(optimizer: Optimizer) -> callable:
    if type(optimizer).__name__ == "SAM":
        return TwoStep()
    if isinstance(optimizer, (LBFGS,)):
        return ClosureStep()
    else:
        return StandardStep()
