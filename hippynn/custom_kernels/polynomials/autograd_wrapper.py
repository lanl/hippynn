"""
Wraps non-pytorch implementations of polynomial evaluation for use with pytorch autograd.

In the backwards pass we have another set of polynomials to evaluate, this time
in the original inputs and the gradient of the loss with respect to the outputs.
We can repeat this procedure as many times as needed, e.g. for the double-backwards
pass when training to forces.
"""

import torch

from ..utils import _lock_device
from .hop_polynomials import hop_polynomial_stages, polynomial_derivative

_POLYNOMIAL_CACHE = {}


def clear_polynomial_cache():
    """Forget the invariant and derivative tables and the evaluators generated from them."""
    from .. import polynomials

    _POLYNOMIAL_CACHE.clear()
    # Clear the padded lookup tables and the generated kernels without
    # importing either optional implementation if it isn't available.
    if hasattr(polynomials, "polynomials_triton"):
        polynomials.polynomials_triton._gather_table.cache_clear()
    if hasattr(polynomials, "polynomials_codegen"):
        polynomials.polynomials_codegen._GENERATED_LEVELS.clear()


def get_polynomial_levels(l_max, n_max, tensor_features, C):
    """
    Returns one list of polynomial tables per stage. Each list starts with the
    forward calculation. We append tables for the backwards passes as needed.
    """
    # All HIP-HOP-NN layers use the same Cartesian basis, even if each has its own
    # copy of C. We can share the polynomials and their derivatives across layers.
    device, dtype = tensor_features.device, tensor_features.dtype
    key = l_max, n_max, device, dtype
    if key not in _POLYNOMIAL_CACHE:
        stages = []
        for coefs, terms, sizes, n_input in hop_polynomial_stages(l_max, n_max, dict(enumerate(C))):
            forward = coefs.to(device, dtype), terms.to(device), sizes.to(device), n_input
            stages.append([forward])
        _POLYNOMIAL_CACHE[key] = stages
    return _POLYNOMIAL_CACHE[key]


def wrap_polynomial_evaluation(evaluate, derivative):
    """Wrap evaluate(x, level), building the next derivative level only on first use.

    A level is either a polynomial table or a set of expressions and its generated kernel.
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
                    levels.append(derivative(levels[-1]))
                return evaluate(x, levels[level])

        @staticmethod
        def backward(ctx, grad_output):
            (x,) = ctx.saved_tensors
            # We want the original inputs followed by the output gradients.
            # Concatenating the transposes lets us do this in one copy with
            # consecutive points contiguous in memory.
            inputs = torch.cat([x.t(), grad_output.t()]).t()
            grad_x = EvaluatePolynomials.apply(inputs, ctx.levels, ctx.level + 1)
            return grad_x, None, None

    return EvaluatePolynomials.apply


def wrap_polynomials(evaluate):
    """Wrap a table evaluator evaluate(x, coefs, terms, sizes) as a HIP-HOP invariant calculation."""

    def evaluate_table(x, table):
        coefs, terms, sizes, _ = table
        return evaluate(x, coefs, terms, sizes)

    evaluate_polynomials = wrap_polynomial_evaluation(evaluate_table, lambda table: polynomial_derivative(*table))

    def hop_invariants(l_max, n_max, tensor_features, C):
        stages = get_polynomial_levels(l_max, n_max, tensor_features, C)
        if len(stages) == 2:
            # Do this outside Function.forward so autograd adds the derivatives
            # through the intermediate to those through the original features.
            intermediate = evaluate_polynomials(tensor_features, stages[0], 0)
            tensor_features = torch.cat([tensor_features.t(), intermediate.t()]).t()
        return evaluate_polynomials(tensor_features, stages[-1], 0)

    return hop_invariants
