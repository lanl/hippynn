"""
Compute indexmul with a sparse-dense matrix multiplication in pytorch.

For one channel, put the values of X in a sparse matrix A as follows::

    A[(u, gamma[p]), (beta[p], k)] += X[alpha[p], u, k]

Multiplying by Z with rows (beta, k) and columns v sums over both the
neighbors and k. We don't have to store the products for all pairs as in
indexmul_pytorch. For multiple channels we put the matrices along the diagonal
of A, so that we only multiply values in the same channel.
"""

import torch
import torch.nn.functional as F

from ..registry import IndexMulKernels
from ..utils import csr_pointers_cached, get_id_and_starts
from .autograd_wrapper import _empty_output, wrap_indexmul
from .indexmul_pytorch import indexmul as pytorch_indexmul


def sparse_indexmul(x, z, alpha, beta, gamma, output_size):
    # The CPU sparse matrix multiply doesn't support half or bfloat16.
    if x.device.type == "cpu" and x.dtype not in (torch.float32, torch.float64):
        return pytorch_indexmul(x, z, alpha, beta, gamma, output_size)

    n_pairs = len(x) if alpha is None else len(alpha)
    if not n_pairs or not x.numel() or not z.numel():
        return _empty_output(x, z, alpha, beta, gamma, output_size).zero_()

    # Store the smaller operand in the sparse matrix, with U*C*K entries per pair.
    swap = x.shape[1] > z.shape[1]
    if swap:
        x, z, alpha, beta = z, x, beta, alpha
    _, u, c, k = x.shape
    nz, v = z.shape[:2]
    ny = n_pairs if gamma is None else output_size
    device = x.device

    # First find the rows and columns for the pairs alone. CSR requires sorted,
    # distinct columns within each row. Pair numbers are already unique.
    if gamma is None:
        starts = torch.arange(ny + 1, device=device)
        columns = torch.arange(n_pairs, device=device) if beta is None else beta.long()
        values = x if alpha is None else x[alpha]
    elif beta is None:
        columns, _, starts = csr_pointers_cached(gamma, ny)
        values = x[columns if alpha is None else alpha[columns]]
    else:
        # Coalesce repeated (gamma, beta) entries before expanding the indices.
        pairs = torch.sparse_coo_tensor(
            torch.stack((gamma, beta)), x if alpha is None else x[alpha], (ny, nz, u, c, k)
        ).coalesce()
        rows, columns = pairs.indices()
        _, starts = get_id_and_starts(rows.contiguous(), ny)
        values = pairs.values()

    # Rows (c, u, gamma), columns (c, beta, k). Each pair contributes K
    # consecutive entries to each of its U rows in each channel.
    offsets = torch.arange(c * u, device=device)[:, None] * len(columns)
    ends = (offsets + starts[1:]).flatten() * k
    columns = torch.arange(c, device=device)[:, None] * nz + columns
    columns = columns.unsqueeze(-1) * k + torch.arange(k, device=device)
    matrix = torch.sparse_csr_tensor(
        F.pad(ends, (1, 0)),
        columns.unsqueeze(1).expand(c, u, -1, -1).contiguous().view(-1),
        values.permute(2, 1, 0, 3).contiguous().view(-1),
        size=(c * u * ny, c * nz * k),
    )
    dense = z.permute(2, 0, 3, 1).reshape(c * nz * k, v)
    result = torch.sparse.mm(matrix, dense).reshape(c, u, ny, v).permute(2, 1, 3, 0)
    if swap:
        result = result.transpose(1, 2)
    return result.contiguous()


indexmul = wrap_indexmul("sparse", cpu=sparse_indexmul, cuda=sparse_indexmul)
sparse_indexmul_kernels = IndexMulKernels("sparse", indexmul)
