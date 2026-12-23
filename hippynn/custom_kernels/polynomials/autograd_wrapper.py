"""
Wraps non-pytorch implementations of polynomial evaluation for use with pytorch autograd.

In the backwards pass we have another set of polynomials to evaluate, this time
in the original inputs and the gradient of the loss with respect to the outputs.
We can repeat this procedure as many times as needed, e.g. for the double-backwards
pass when training to forces.
"""

from itertools import count
from weakref import WeakValueDictionary

import torch

from ..utils import _lock_device
from .hop_polynomials import hop_polynomial_stages, polynomial_derivative

_POLYNOMIAL_CACHE = {}


class PolynomialLevels:
    """A set of polynomials and its successive derivatives, built as needed.

    The forward calculation can be a table or a generated kernel with its
    expressions. Only its integer ID and output width need to enter the graph.
    Prepare the polynomials before compiling and keep them for the lifetime
    of the compiled calculation. The IDs are local to this process.
    """

    # For developers: The caching mechanism here may not be safe for graph capturing
    # if a captured graph is loaded in another process where the same ID can refer to different polynomials.

    # The caller, the HIP-HOP cache or a pending backwards pass owns the
    # polynomials. Don't keep them alive just because we assigned them an ID.
    # Never reuse an ID: a compiled graph may still refer to it.
    _ids = count()
    _by_id = WeakValueDictionary()

    def __init__(self, forward, n_outputs):
        self.levels = [forward]
        self.n_outputs = n_outputs
        self.id = next(self._ids)
        self._by_id[self.id] = self

    @classmethod
    def lookup(cls, polynomial_id):
        try:
            return cls._by_id[polynomial_id]
        except KeyError:
            raise RuntimeError(f"Polynomial set {polynomial_id} is no longer registered. Rebuild the calculation.") from None


def clear_polynomial_cache():
    """Forget the invariant and derivative tables and the evaluators generated from them."""
    from .. import polynomials

    _POLYNOMIAL_CACHE.clear()
    # Clear the padded lookup tables and the generated kernels without
    # importing any optional implementation that isn't available.
    if hasattr(polynomials, "polynomials_triton"):
        polynomials.polynomials_triton._gather_table.cache_clear()
    if hasattr(polynomials, "polynomials_codegen"):
        polynomials.polynomials_codegen._GENERATED_LEVELS.clear()
    if hasattr(polynomials, "polynomials_mps"):
        polynomials.polynomials_mps._GENERATED_LEVELS.clear()


def get_polynomial_levels(l_max, n_max, tensor_features, C):
    """
    Returns the polynomials for each stage of the HIP-HOP calculation.
    """
    # All HIP-HOP-NN layers use the same Cartesian basis, even if each has its own
    # copy of C. We can share the polynomials and their derivatives across layers.
    device, dtype = tensor_features.device, tensor_features.dtype
    key = l_max, n_max, device, dtype
    if key not in _POLYNOMIAL_CACHE:
        stages = []
        for coefs, terms, sizes, n_input in hop_polynomial_stages(l_max, n_max, dict(enumerate(C))):
            forward = coefs.to(device, dtype), terms.to(device), sizes.to(device), n_input
            stages.append(PolynomialLevels(forward, len(sizes)))
        _POLYNOMIAL_CACHE[key] = stages
    return _POLYNOMIAL_CACHE[key]


def wrap_polynomial_evaluation(name, evaluate, derivative, *, device, points_contiguous=False):
    """Register evaluate(x, level) and its derivatives as a single custom op."""

    @torch.library.custom_op(f"hippynn::evaluate_polynomials_{name}", mutates_args=(), device_types=device)
    def _evaluate(x: torch.Tensor, polynomial_id: int, level: int, n_outputs: int) -> torch.Tensor:
        levels = PolynomialLevels.lookup(polynomial_id).levels
        # The levels are shared. Take the lock before adding a new derivative.
        with _lock_device(x):
            while len(levels) <= level:
                levels.append(derivative(levels[-1]))
            result = evaluate(x, levels[level])
        if result.shape[1] != n_outputs:
            raise ValueError(f"Expected {n_outputs} polynomials, got {result.shape[1]}.")
        return result

    @_evaluate.register_fake
    def _empty_output(x, polynomial_id, level, n_outputs):
        if points_contiguous:
            return x.new_empty((n_outputs, x.shape[0])).t()
        return x.new_empty((x.shape[0], n_outputs))

    def setup_context(ctx, inputs, output):
        x, polynomial_id, level, _ = inputs
        ctx.save_for_backward(x)
        ctx.polynomial_id = polynomial_id
        ctx.level = level
        # Keep the polynomials alive for eager backward even if the cache is
        # cleared. A symbolic ID during tracing isn't a key we can look up.
        if isinstance(polynomial_id, int):
            ctx.polynomials = PolynomialLevels._by_id.get(polynomial_id)

    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        # Concatenating the transposes lets us put the gradients after the
        # original inputs in one copy, with consecutive points contiguous.
        inputs = torch.cat([x.t(), grad_output.t()]).t()
        # One derivative for each input column, regardless of the degree.
        grad_x = _evaluate(inputs, ctx.polynomial_id, ctx.level + 1, x.shape[1])
        return grad_x, None, None, None

    _evaluate.register_autograd(backward, setup_context=setup_context)

    def evaluate_polynomials(x, polynomials):
        return _evaluate(x, polynomials.id, 0, polynomials.n_outputs)

    return evaluate_polynomials


def wrap_polynomial_table(name, evaluate, *, device):
    """Add autograd to a table evaluator evaluate(x, coefs, terms, sizes)."""

    def evaluate_table(x, table):
        coefs, terms, sizes, n_input = table
        if x.ndim != 2 or x.shape[1] != n_input:
            raise ValueError(f"Expected a matrix with {n_input} input columns.")
        if not (coefs.device == terms.device == sizes.device == x.device and coefs.dtype == x.dtype):
            raise ValueError("Polynomial table and inputs must agree in device and floating point type.")
        return evaluate(x, coefs, terms, sizes)

    return wrap_polynomial_evaluation(name, evaluate_table, lambda table: polynomial_derivative(*table), device=device)


def evaluate_invariants(evaluate_polynomials, l_max, n_max, tensor_features, C):
    """Evaluate the HIP-HOP invariants using one or two polynomial tables."""
    stages = get_polynomial_levels(l_max, n_max, tensor_features, C)
    if len(stages) == 2:
        # Do this outside the op so autograd adds the derivatives through
        # the intermediate to those through the original features.
        intermediate = evaluate_polynomials(tensor_features, stages[0])
        tensor_features = torch.cat([tensor_features.t(), intermediate.t()]).t()
    return evaluate_polynomials(tensor_features, stages[-1])
