"""PyTorch reference for indexed bilinear contractions."""

from ..registry import IndexMulKernels


def indexmul(x, z, alpha, beta, gamma=None, output_size=None):
    """
    For each pair p, accumulate into y[gamma[p], u, v, c] the inner product over k of
    x[alpha[p], u, c, k] and z[beta[p], v, c, k]. Indices must be in bounds.

    A None index denotes the pair identity: the corresponding tensor already has one row
    per pair. With gamma=None the output has one row per pair; otherwise output_size gives
    the number of rows, including atoms with no pairs.
    """
    if alpha is not None:
        x = x[alpha]
    if beta is not None:
        z = z[beta]
    pairs = (x.unsqueeze(2) * z.unsqueeze(1)).sum(-1)
    if gamma is None:
        return pairs
    output = pairs.new_zeros((output_size, *pairs.shape[1:]))
    return output.index_add_(0, gamma, pairs)


pytorch_indexmul_kernels = IndexMulKernels("pytorch", indexmul)
