"""
numba implementation of hop_invariants, which evaluates the invariants as polynomials in the tensor features on CPU.

See :mod:`hippynn.custom_kernels.polynomials.hop_polynomials` for the representation of the polynomials.
"""

import numba
import numpy as np
from ..env.tensor_wrapper import via_numpy
from ..registry import PolynomialKernels
from .autograd_wrapper import get_polynomial_levels, wrap_polynomials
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


evaluate_polynomials = wrap_polynomials(evaluate_polynomials_kernel)


def hop_invariants(l_max, n_max, tensor_features, C):
    if tensor_features.device.type != "cpu" or tensor_features.shape[0] == 0 or l_max <= PYTORCH_L_MAX:
        return hop_invariants_alternative(l_max, n_max, tensor_features, C)
    levels = get_polynomial_levels(l_max, n_max, tensor_features, C)
    return evaluate_polynomials(tensor_features, levels, 0)


numba_polynomial_kernels = PolynomialKernels("numba", hop_invariants)
