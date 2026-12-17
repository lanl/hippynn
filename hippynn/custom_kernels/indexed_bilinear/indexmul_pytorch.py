"""
Pure pytorch implementation of indexmul.
"""

from ..registry import IndexMulKernels


def indexmul(x, z, alpha, beta, gamma=None, output_size=None):
    """
    Computes the inner product over k of ``x[alpha[p], u, c, k]`` and
    ``z[beta[p], v, c, k]`` for each pair p, accumulating the result onto
    ``y[gamma[p], u, v, c]``. For K = 1 this is just the outer product over
    u and v for each value of c.

    If any of the index tensors is None, we use the pair number itself for
    that index. For example, for envsum the sensitivities are already given
    for each pair, so alpha is None, beta is pair_second and gamma is pair_first.
    Use the same floating point type for x and z, and int32 or int64 for the
    indices. All tensors should be on the same device and all indices in bounds.

    See the :doc:`/user_guide/ckernels` section of the documentation for more information.

    :param x: (Nx, U, C, K) floating point tensor
    :param z: (Nz, V, C, K) floating point tensor
    :param alpha: (n_pairs,) index tensor indicating rows of x, or None
    :param beta: (n_pairs,) index tensor indicating rows of z, or None
    :param gamma: (n_pairs,) index tensor indicating rows of y, or None
    :param output_size: number of rows Ny, including rows with no pairs. Required if gamma is given.
    :return: y (Ny, U, V, C) floating point tensor. If gamma is None, Ny is n_pairs.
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
