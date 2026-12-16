"""
numba implementation of hop_invariants, which evaluates the invariants as polynomials in the tensor features on CPU.

See :mod:`hippynn.custom_kernels.polynomials.hop_polynomials` for the representation of the polynomials.
"""
import numba
import numpy as np
import torch
from ..env.tensor_wrapper import via_numpy
from ..registry import PolynomialKernels
from ..utils import _lock_device
from .hop_polynomials import hop_polynomials, polynomial_derivative
from .polynomials_pytorch import calc_invariants as hop_invariants_alternative

PYTORCH_L_MAX = 1  #: hop_invariants uses pytorch up to this l_max, which is faster for these few invariants.
POINT_BLOCK_SIZE = 256


@via_numpy
@numba.jit(nopython=True, parallel=True)
def evaluate_polynomials_kernel(x, coefs, terms, sizes):
    # Each monomial is evaluated on a block of points at once, so x and the output are transposed to make points contiguous.
    n_points = x.shape[0]
    xt = x.T.copy()
    output = np.zeros((sizes.shape[0], n_points), dtype=x.dtype)
    for block in numba.prange((n_points + POINT_BLOCK_SIZE - 1) // POINT_BLOCK_SIZE):
        start = block * POINT_BLOCK_SIZE
        end = min(start + POINT_BLOCK_SIZE, n_points)
        monomial = np.empty(end - start, dtype=x.dtype)
        monomial_id = 0
        for poly in range(sizes.shape[0]):
            for _ in range(sizes[poly]):
                monomial[:] = coefs[monomial_id]
                for term in terms[monomial_id]:
                    if term < 0:  # Terms are padded with -1 at the end.
                        break
                    monomial *= xt[term, start:end]
                output[poly, start:end] += monomial
                monomial_id += 1
    return output.T.copy()


# EvaluatePolynomials and hop_invariants duplicate polynomials_triton apart from the kernel; they could be combined.
class EvaluatePolynomials(torch.autograd.Function):
    """
    Evaluates level `level` of a list of polynomial collections, where each level is the derivative
    of the previous one; the backward pass evaluates the next level, so this is differentiable to any order.
    """

    @staticmethod
    def forward(ctx, x, levels, level):
        ctx.save_for_backward(x)
        ctx.levels = levels
        ctx.level = level

        with _lock_device(x):  # levels is shared through the cache, so only one thread may append.
            if len(levels) == level:
                levels.append(polynomial_derivative(*levels[-1]))
        coefs, terms, sizes, _ = levels[level]
        return evaluate_polynomials_kernel(x, coefs, terms, sizes)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        grad_x = EvaluatePolynomials.apply(torch.cat([x, grad_output], dim=1), ctx.levels, ctx.level + 1)
        return grad_x, None, None


_POLYNOMIAL_CACHE = {}


def hop_invariants(l_max, n_max, tensor_features, C):
    if tensor_features.device.type != "cpu" or tensor_features.shape[0] == 0 or l_max <= PYTORCH_L_MAX:
        return hop_invariants_alternative(l_max, n_max, tensor_features, C)

    # Polynomials depend on the bases C, which are constant, so they are cached by their storage.
    dtype = tensor_features.dtype
    key = l_max, n_max, dtype, *(c.data_ptr() for c in C)
    if key not in _POLYNOMIAL_CACHE:
        coefs, terms, sizes, n_input = hop_polynomials(l_max, n_max, dict(enumerate(C)))
        _POLYNOMIAL_CACHE[key] = [(coefs.to(dtype), terms, sizes, n_input)]
    return EvaluatePolynomials.apply(tensor_features, _POLYNOMIAL_CACHE[key], 0)


numba_polynomial_kernels = PolynomialKernels("numba", hop_invariants)
