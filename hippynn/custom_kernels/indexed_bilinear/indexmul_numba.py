"""
numba implementation of indexmul for CPU.

For sums over neighbors, e.g. envsum, we parallelize over atoms and loop over
the neighbors of each atom in order. For sums such as sensesum we parallelize
over pairs instead. In either case only one thread writes to each row, so the
order of summation does not depend on the number of threads.
"""

import numba
import numpy as np
import torch

from ..registry import IndexMulKernels
from ..utils import csr_pointers_cached
from .autograd_wrapper import _empty_output, wrap_indexmul
from .indexmul_pytorch import indexmul as pytorch_indexmul

try:
    from .indexmul_sparse import sparse_indexmul
except ImportError:
    sparse_indexmul = None  # Use dense pytorch on the GPU.


# Allowing reassociation lets LLVM do the sum over k in parallel. In our float32
# tests it computed eight partial sums at once using SIMD and added them in a tree.
# This saves us from writing a separate loop for each vector width, although the
# order of the additions (and hence roundoff) can depend on the CPU.
@numba.njit(parallel=True, fastmath={"reassoc"}, cache=True)
def _contract(x, z, alpha, beta, starts, order, y):
    # An empty index array means to use the pair number itself. If we have one
    # output per pair we don't need to sort, so starts and order are also empty.
    for row in numba.prange(y.shape[0]):
        start = starts[row] if starts.size else row
        stop = starts[row + 1] if starts.size else row + 1
        for edge in range(start, stop):
            p = order[edge] if order.size else edge
            a = alpha[p] if alpha.size else p
            b = beta[p] if beta.size else p
            if x.shape[3] == 1 and x.shape[2] == 1:
                # For the outer product there is no sum over k. We can vectorize
                # the innermost loop over v, which is contiguous in both z and y.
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


def numba_indexmul(x, z, alpha, beta, gamma, output_size):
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
    # The transposes in the backwards pass can make the last index non-contiguous.
    # Make a contiguous copy, if needed, before looping over neighbors.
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


indexmul = wrap_indexmul("numba", cpu=numba_indexmul, cuda=sparse_indexmul)
numba_indexmul_kernels = IndexMulKernels("numba", indexmul)
