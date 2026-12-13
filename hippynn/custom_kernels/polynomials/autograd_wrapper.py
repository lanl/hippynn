"""
Wraps non-pytorch implementations of polynomial evaluation for use with pytorch autograd.

In the backwards pass we have another set of polynomials to evaluate, this time
in the original inputs and the gradient of the loss with respect to the outputs.
We can repeat this procedure as many times as needed, e.g. for the double-backwards
pass when training to forces.
"""

import torch

from ..utils import _lock_device
from .hop_polynomials import hop_polynomials, polynomial_derivative

_POLYNOMIAL_CACHE = {}


def clear_polynomial_cache():
    """Forget the invariant and derivative tables and the evaluators generated from them."""
    from .. import polynomials

    _POLYNOMIAL_CACHE.clear()
    # Both triton implementations use the tables as cache keys. Clear those references
    # too, without importing either optional implementation if it isn't available.
    if hasattr(polynomials, "polynomials_triton"):
        polynomials.polynomials_triton._gather_table.cache_clear()
    if hasattr(polynomials, "polynomials_codegen"):
        polynomials.polynomials_codegen.generated_kernel.cache_clear()


def get_polynomial_levels(l_max, n_max, tensor_features, C):
    """
    Returns a list of sets of polynomials. The first gives the invariants, the
    second gives their backwards pass, etc. We add to the list as needed.
    """
    # All HIP-HOP-NN layers use the same Cartesian basis, even if each has its own
    # copy of C. We can share the polynomials and their derivatives across layers.
    device, dtype = tensor_features.device, tensor_features.dtype
    key = l_max, n_max, device, dtype
    if key not in _POLYNOMIAL_CACHE:
        coefs, terms, sizes, n_input = hop_polynomials(l_max, n_max, dict(enumerate(C)))
        _POLYNOMIAL_CACHE[key] = [(coefs.to(device, dtype), terms.to(device), sizes.to(device), n_input)]
    return _POLYNOMIAL_CACHE[key]


def wrap_polynomials(evaluate):
    """
    :param evaluate: non-autograd implementation of evaluate_polynomials(x, coefs, terms, sizes)
    :return: evaluate_polynomials(x, levels, level) wrapped for use with pytorch autograd
    """

    class EvaluatePolynomials(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, levels, level):
            ctx.save_for_backward(x)
            ctx.levels = levels
            ctx.level = level

            # Since levels is shared, we also need the lock when adding the
            # polynomials for a backwards pass for the first time.
            with _lock_device(x):
                if len(levels) == level:
                    levels.append(polynomial_derivative(*levels[-1]))
                coefs, terms, sizes, _ = levels[level]
                return evaluate(x, coefs, terms, sizes)

        @staticmethod
        def backward(ctx, grad_output):
            (x,) = ctx.saved_tensors
            # We want the original inputs followed by the output gradients.
            # Concatenating the transposes lets us do this in one copy with
            # consecutive points contiguous in memory.
            inputs = torch.cat([x.t(), grad_output.t()]).t()
            grad_x = evaluate_polynomials(inputs, ctx.levels, ctx.level + 1)
            return grad_x, None, None

    evaluate_polynomials = EvaluatePolynomials.apply
    return evaluate_polynomials
