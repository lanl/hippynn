"""
Wrap polynomial evaluators for use with pytorch autograd.

The gradient of p(x) contracted with g is another polynomial in (x, g). The same
implementation evaluates every derivative level, so this is differentiable to any order.
"""

import torch

from ..utils import _lock_device
from .hop_polynomials import hop_polynomials, polynomial_derivative


_POLYNOMIAL_CACHE = {}


def _concatenate(x, grad_output):
    return torch.cat([x, grad_output], dim=1)


def wrap_polynomials(evaluate, concatenate=_concatenate):
    """
    :param evaluate: evaluate one table given x, coefs, terms and sizes.
    :param concatenate: form the input (x, g) in the layout preferred by the evaluator.
    :return: differentiable implementation of hop_invariants, before device and small-basis fallbacks.
    """

    class EvaluatePolynomials(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, levels, level):
            ctx.save_for_backward(x)
            ctx.levels = levels
            ctx.level = level

            # The lock serializes the kernel launch and the append to levels, shared through the cache.
            with _lock_device(x):
                if len(levels) == level:
                    levels.append(polynomial_derivative(*levels[-1]))
                coefs, terms, sizes, _ = levels[level]
                return evaluate(x, coefs, terms, sizes)

        @staticmethod
        def backward(ctx, grad_output):
            (x,) = ctx.saved_tensors
            inputs = concatenate(x, grad_output)
            grad_x = EvaluatePolynomials.apply(inputs, ctx.levels, ctx.level + 1)
            return grad_x, None, None

    def hop_invariants(l_max, n_max, tensor_features, C):
        # Polynomials depend on the bases C, which are constant, so they are cached by their storage.
        device, dtype = tensor_features.device, tensor_features.dtype
        key = l_max, n_max, device, dtype, *(c.data_ptr() for c in C)
        if key not in _POLYNOMIAL_CACHE:
            coefs, terms, sizes, n_input = hop_polynomials(l_max, n_max, dict(enumerate(C)))
            _POLYNOMIAL_CACHE[key] = [(coefs.to(device, dtype), terms.to(device), sizes.to(device), n_input)]
        return EvaluatePolynomials.apply(tensor_features, _POLYNOMIAL_CACHE[key], 0)

    return hop_invariants
