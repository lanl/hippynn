"""
Wraps non-pytorch implementations of indexmul for use with pytorch autograd.

For each pair p, indexmul computes::

    Y[gamma[p],u,v,c] += sum_k X[alpha[p],u,c,k] Z[beta[p],v,c,k]

If G is the gradient of the loss with respect to Y, we have in the backwards pass::

    dX[alpha[p],u,c,k] += sum_v G[gamma[p],u,v,c] Z[beta[p],v,c,k]
    dZ[beta[p],v,c,k]  += sum_u G[gamma[p],u,v,c] X[alpha[p],u,c,k]

Notice that these are both indexmul operations. For example, to compute dX we sum
over v instead of k and accumulate onto alpha instead of gamma. We can interchange
the axes without copying the tensors. As with envsum, we use the same implementation
in the backwards and double-backwards passes, even if the user has since called
set_custom_kernels.
"""

import torch
from torch import Tensor

from .indexmul_pytorch import indexmul as pytorch_indexmul


def _empty_output(x, z, alpha, beta, gamma, output_size):
    if gamma is None:
        # If alpha is None, x already has one row for each pair.
        output_size = x.shape[0] if alpha is None else alpha.shape[0]
    return x.new_empty((output_size, x.shape[1], z.shape[1], x.shape[2]))


def _setup_context(ctx, inputs, output):
    x, z, alpha, beta, gamma, _ = inputs
    ctx.save_for_backward(x, z, alpha, beta, gamma)


def wrap_indexmul(name, *, cpu=None, cuda=None, mps=None):
    """
    Registers a separate pytorch operation for each implementation. For example,
    if we select numba and pass in tensors on the GPU, we use sparse pytorch
    when available, even if we also have the triton implementation.

    :param name: name of the implementation in IndexMulKernels
    :param cpu: non-autograd implementation of indexmul for CPU, or None to use pytorch
    :param cuda: non-autograd implementation of indexmul for GPU, or None to use pytorch
    :param mps: non-autograd implementation of indexmul for Apple GPUs, or None to use pytorch
    :return: indexmul wrapped for use with pytorch autograd
    """

    @torch.library.custom_op(f"hippynn::indexmul_{name}", mutates_args=())
    def _indexmul(
        x: Tensor,
        z: Tensor,
        alpha: Tensor | None,
        beta: Tensor | None,
        gamma: Tensor | None,
        output_size: int | None,
    ) -> Tensor:
        return pytorch_indexmul(x, z, alpha, beta, gamma, output_size)

    if cpu is not None:
        _indexmul.register_kernel("cpu", cpu)
    if cuda is not None:
        _indexmul.register_kernel("cuda", cuda)
    if mps is not None:
        _indexmul.register_kernel("mps", mps)
    _indexmul.register_fake(_empty_output)

    def _backward(ctx, grad_output):
        x, z, alpha, beta, gamma = ctx.saved_tensors
        need_grad_x, need_grad_z, *_ = ctx.needs_input_grad
        grad_x = grad_z = None

        # indexmul always sums over the last index, so put V or U last in both inputs.
        # In the result we still have to interchange K and C to get the shape of X or Z.
        if need_grad_x:
            # For dX we sum over V and accumulate onto alpha.
            grad_v_last = grad_output.transpose(2, 3)  # [Ny, U, C, V]
            z_v_last = z.transpose(1, 3)  # [Nz, K, C, V]
            grad_x = _indexmul(grad_v_last, z_v_last, gamma, beta, alpha, x.shape[0])  # [Nx, U, K, C]
            grad_x = grad_x.transpose(2, 3)  # [Nx, U, C, K]

        if need_grad_z:
            # For dZ we sum over U and accumulate onto beta.
            grad_u_last = grad_output.permute(0, 2, 3, 1)  # [Ny, V, C, U]
            x_u_last = x.transpose(1, 3)  # [Nx, K, C, U]
            grad_z = _indexmul(grad_u_last, x_u_last, gamma, alpha, beta, z.shape[0])  # [Nz, V, K, C]
            grad_z = grad_z.transpose(2, 3)  # [Nz, V, C, K]

        return grad_x, grad_z, None, None, None, None

    _indexmul.register_autograd(_backward, setup_context=_setup_context)

    def indexmul(x, z, alpha, beta, gamma=None, output_size=None):
        """
        Computes the inner product of x and z over the last index for each pair,
        accumulating the result onto gamma. If an index tensor is None, we use
        the pair number for that index.

        Use the same floating point type for x and z, and int32 or int64 for the
        indices. All tensors should be on the same device and all indices in bounds.

        :param x: (Nx, U, C, K) floating point tensor
        :param z: (Nz, V, C, K) floating point tensor
        :param alpha: (n_pairs,) index tensor indicating rows of x, or None
        :param beta: (n_pairs,) index tensor indicating rows of z, or None
        :param gamma: (n_pairs,) index tensor indicating rows of y, or None
        :param output_size: number of rows Ny, including rows with no pairs. Required if gamma is given.
        :return: y (Ny, U, V, C) floating point tensor. If gamma is None, Ny is n_pairs.
        """
        if x.ndim != 4 or z.ndim != 4:
            raise ValueError("Expected x[Nx, U, C, K] and z[Nz, V, C, K]")
        if x.shape[2:] != z.shape[2:]:
            raise ValueError("indexmul operands must have matching C and K dimensions")
        if x.device != z.device or x.dtype != z.dtype or not x.is_floating_point():
            raise TypeError("indexmul operands must have the same floating dtype and device")

        # We know the number of atoms from the shape of the features or the environment.
        # Using gamma.max() + 1 would synchronize the GPU and miss any atoms at the end
        # of the list which have no neighbors.
        if gamma is not None and (output_size is None or output_size < 0):
            raise ValueError("An indexed output requires a non-negative output_size")

        n_pairs = len(alpha) if alpha is not None else len(x)
        if beta is None and len(z) != n_pairs:
            raise ValueError("Pair-indexed operands must have the same number of rows")
        for index in (alpha, beta, gamma):
            if index is None:
                continue
            if index.shape != (n_pairs,) or index.device != x.device:
                raise ValueError("Expected one index per pair on the operand device")
            if index.dtype not in (torch.int32, torch.int64):
                raise ValueError("Expected int32 or int64 indices")

        # In the backwards pass even gamma can be used to index an input tensor.
        alpha = alpha.contiguous() if alpha is not None else None
        beta = beta.contiguous() if beta is not None else None
        gamma = gamma.contiguous() if gamma is not None else None
        return _indexmul(x, z, alpha, beta, gamma, output_size)

    return indexmul
