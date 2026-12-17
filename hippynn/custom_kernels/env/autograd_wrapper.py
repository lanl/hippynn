"""
Register envsum, sensesum and featsum for use with pytorch autograd.

In the backwards pass for each sum we use the other two sums. For example, given
the gradient of the loss with respect to the environment, we use sensesum to
compute the gradient with respect to the sensitivities and featsum for the features.
We register the three together so that even if the user changes the active kernels
we use the same implementation in the backwards and double-backwards passes.
"""

import torch
from torch import Tensor

from ..utils import _lock_device


def _setup_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _empty_env(sense, feat, pfirst, psecond):
    return feat.new_empty((feat.shape[0], sense.shape[1], feat.shape[1]))


def _empty_sense(env, feat, pfirst, psecond):
    return feat.new_empty((pfirst.shape[0], env.shape[1]))


def _empty_feat(env, sense, pfirst, psecond):
    return env.new_empty((env.shape[0], env.shape[2]))


def wrap_envops(name, envsum_impl, sensesum_impl, featsum_impl):
    """
    Register a separate set of three pytorch operations for each implementation.

    :param name: name of the implementation in MessagePassingKernels
    :param envsum_impl: non-autograd implementation of envsum
    :param sensesum_impl: non-autograd implementation of sensesum
    :param featsum_impl: non-autograd implementation of featsum
    :return: envsum, sensesum and featsum wrapped for use with pytorch autograd
    """

    @torch.library.custom_op(f"hippynn::envsum_{name}", mutates_args=())
    def envsum(sense: Tensor, feat: Tensor, pfirst: Tensor, psecond: Tensor) -> Tensor:
        if pfirst.shape[0] == 0:
            if sense.shape[0] != 0 or psecond.shape[0] != 0:
                raise ValueError("Inconsistent shapes for envsum.")
            return _empty_env(sense, feat, pfirst, psecond).zero_()
        with _lock_device(feat):
            return envsum_impl(sense, feat, pfirst, psecond)

    @torch.library.custom_op(f"hippynn::sensesum_{name}", mutates_args=())
    def sensesum(env: Tensor, feat: Tensor, pfirst: Tensor, psecond: Tensor) -> Tensor:
        if pfirst.shape[0] == 0:
            if psecond.shape[0] != 0 or feat.shape != (env.shape[0], env.shape[2]):
                raise ValueError("Inconsistent shapes for sensesum.")
            return _empty_sense(env, feat, pfirst, psecond)
        with _lock_device(feat):
            return sensesum_impl(env, feat, pfirst, psecond)

    @torch.library.custom_op(f"hippynn::featsum_{name}", mutates_args=())
    def featsum(env: Tensor, sense: Tensor, pfirst: Tensor, psecond: Tensor) -> Tensor:
        if pfirst.shape[0] == 0:
            if psecond.shape[0] != 0 or sense.shape != (0, env.shape[1]):
                raise ValueError("Inconsistent shapes for featsum.")
            return _empty_feat(env, sense, pfirst, psecond).zero_()
        with _lock_device(env):
            return featsum_impl(env, sense, pfirst, psecond)

    def envsum_backward(ctx, grad_env):
        sense, feat, pfirst, psecond = ctx.saved_tensors
        grad_sense = sensesum(grad_env, feat, pfirst, psecond) if ctx.needs_input_grad[0] else None
        grad_feat = featsum(grad_env, sense, pfirst, psecond) if ctx.needs_input_grad[1] else None
        return grad_sense, grad_feat, None, None

    def sensesum_backward(ctx, grad_sense):
        env, feat, pfirst, psecond = ctx.saved_tensors
        grad_env = envsum(grad_sense, feat, pfirst, psecond) if ctx.needs_input_grad[0] else None
        grad_feat = featsum(env, grad_sense, pfirst, psecond) if ctx.needs_input_grad[1] else None
        return grad_env, grad_feat, None, None

    def featsum_backward(ctx, grad_feat):
        env, sense, pfirst, psecond = ctx.saved_tensors
        grad_env = envsum(sense, grad_feat, pfirst, psecond) if ctx.needs_input_grad[0] else None
        grad_sense = sensesum(env, grad_feat, pfirst, psecond) if ctx.needs_input_grad[1] else None
        return grad_env, grad_sense, None, None

    envsum.register_fake(_empty_env)
    sensesum.register_fake(_empty_sense)
    featsum.register_fake(_empty_feat)
    envsum.register_autograd(envsum_backward, setup_context=_setup_context)
    sensesum.register_autograd(sensesum_backward, setup_context=_setup_context)
    featsum.register_autograd(featsum_backward, setup_context=_setup_context)
    return envsum, sensesum, featsum
