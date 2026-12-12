"""
Numba CPU implementation of indexmul.

As in the triton implementation, each output row belongs to one owner. For a pair
output this is one pair; for an atom output it is a row of the stable CSR table,
with a serial loop over its neighbors. Only one thread writes each row, so the
summation order is independent of the number of threads.
"""

import numba
import numpy as np
import torch

from ..registry import IndexMulKernels
from ..utils import csr_pointers_cached
from .autograd_wrapper import _indexmul, _empty_output, indexmul
from .indexmul_pytorch import indexmul as pytorch_indexmul


# With reassociation, LLVM parallelized the K reduction in our float32 tests:
# eight SIMD lanes accumulated partial sums, then combined them in a tree.
# This avoids hand-written lanes, but the rounding order can vary by target.
@numba.njit(parallel=True, fastmath={"reassoc"}, cache=True)
def _contract(x, z, alpha, beta, starts, order, y):
    # Empty index arrays denote pair order. The pair-owned case needs no sorting.
    for row in numba.prange(y.shape[0]):
        start = starts[row] if starts.size else row
        stop = starts[row + 1] if starts.size else row + 1
        for edge in range(start, stop):
            p = order[edge] if order.size else edge
            a = alpha[p] if alpha.size else p
            b = beta[p] if beta.size else p
            if x.shape[3] == 1 and x.shape[2] == 1:
                # Outer product: there is no K reduction, so vectorize over the contiguous V axis.
                for u in range(x.shape[1]):
                    xv = x[a, u, 0, 0]
                    for v in range(z.shape[1]):
                        y[row, u, v, 0] += xv * z[b, v, 0, 0]
            else:
                for u in range(x.shape[1]):
                    for v in range(z.shape[1]):
                        for c in range(x.shape[2]):
                            value = x[a, u, c, 0] * z[b, v, c, 0]
                            for k in range(1, x.shape[3]):
                                value += x[a, u, c, k] * z[b, v, c, k]
                            y[row, u, v, c] += value


@_indexmul.register_kernel("cpu")
def _cpu_indexmul(x, z, alpha, beta, gamma, output_size):
    if x.dtype not in (torch.float32, torch.float64):
        return pytorch_indexmul(x, z, alpha, beta, gamma, output_size)
    output = _empty_output(x, z, alpha, beta, gamma, output_size).zero_()
    if not x.numel() or not z.numel() or not output.numel():
        return output
    empty = np.empty(0, dtype=np.int64)
    if gamma is None:
        starts = order = empty
    else:
        order, _, starts = csr_pointers_cached(gamma, output_size)
        starts, order = starts.numpy(), order.numpy()
    # Rotated operands often have a strided reduction axis. Copy once rather than per neighbor.
    _contract(
        x.detach().contiguous().numpy(),
        z.detach().contiguous().numpy(),
        alpha.numpy() if alpha is not None else empty,
        beta.numpy() if beta is not None else empty,
        starts,
        order,
        output.numpy(),
    )
    return output


def numba_indexmul(x, z, alpha, beta, gamma=None, output_size=None):
    impl = indexmul if x.device.type == "cpu" else pytorch_indexmul
    return impl(x, z, alpha, beta, gamma, output_size)


numba_indexmul_kernels = IndexMulKernels("numba", numba_indexmul)
