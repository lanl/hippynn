"""
Wrap the CPU and GPU indexmul kernels for use with pytorch autograd.

Y[gamma(p),u,v,c] += sum_k X[alpha(p),u,c,k] Z[beta(p),v,c,k].
With G = dL/dY, the adjoints are the same contraction with rotated roles:

    dX[alpha(p),u,c,k] += sum_v G[gamma(p),u,v,c] Z[beta(p),v,c,k]
    dZ[beta(p),v,c,k]  += sum_u G[gamma(p),u,v,c] X[alpha(p),u,c,k]

The reduction axis K and V (or U) swap, and the owner map becomes alpha (or beta).
Both rotations use strided views. Calling the same op again keeps higher derivatives
on the same kernels, even if set_custom_kernels is called between forward and backward.
"""

import torch
from torch import Tensor

from .indexmul_pytorch import indexmul as pytorch_indexmul


def _empty_output(x, z, alpha, beta, gamma, output_size):
    if gamma is None:
        # One output per pair. Without alpha, x itself has one row per pair.
        output_size = len(x) if alpha is None else len(alpha)
    return x.new_empty((output_size, x.shape[1], z.shape[1], x.shape[2]))


def _setup_context(ctx, inputs, output):
    x, z, alpha, beta, gamma, _ = inputs
    ctx.save_for_backward(x, z, alpha, beta, gamma)


def wrap_indexmul(name, *, cpu=None, cuda=None):
    """Build a differentiable indexmul for one named implementation in IndexMulKernels.

    Each implementation has its own device dispatch. For example, selecting Numba on
    CUDA falls back to PyTorch even when the Triton implementation is also registered.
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
    _indexmul.register_fake(_empty_output)

    def _backward(ctx, grad_output):
        x, z, alpha, beta, gamma = ctx.saved_tensors
        need_grad_x, need_grad_z, *_ = ctx.needs_input_grad
        grad_x = grad_z = None

        # indexmul reduces the last axis. Move V or U there in both operands, then
        # swap K and C in the result to recover the original input layout.
        if need_grad_x:
            # Sum over V and accumulate into the rows of X selected by alpha.
            grad_v_last = grad_output.transpose(2, 3)  # [Ny, U, C, V]
            z_v_last = z.transpose(1, 3)  # [Nz, K, C, V]
            grad_x = _indexmul(grad_v_last, z_v_last, gamma, beta, alpha, x.shape[0])  # [Nx, U, K, C]
            grad_x = grad_x.transpose(2, 3)  # [Nx, U, C, K]

        if need_grad_z:
            # Sum over U and accumulate into the rows of Z selected by beta.
            grad_u_last = grad_output.permute(0, 2, 3, 1)  # [Ny, V, C, U]
            x_u_last = x.transpose(1, 3)  # [Nx, K, C, U]
            grad_z = _indexmul(grad_u_last, x_u_last, gamma, alpha, beta, z.shape[0])  # [Nz, V, K, C]
            grad_z = grad_z.transpose(2, 3)  # [Nz, V, C, K]

        return grad_x, grad_z, None, None, None, None

    _indexmul.register_autograd(_backward, setup_context=_setup_context)

    def indexmul(x, z, alpha, beta, gamma=None, output_size=None):
        """Contract x[Nx, U, C, K] and z[Nz, V, C, K] over K to produce y[Ny, U, V, C].

        Each index maps pairs to rows of its tensor. None denotes the identity map.
        With gamma=None, Ny is the number of pairs. Otherwise the caller supplies Ny
        as output_size, including rows with no pairs. As for envsum, indices must be in bounds.
        """
        if x.ndim != 4 or z.ndim != 4:
            raise ValueError("Expected x[Nx, U, C, K] and z[Nz, V, C, K]")
        if x.shape[2:] != z.shape[2:]:
            raise ValueError("indexmul operands must have matching C and K dimensions")
        if x.device != z.device or x.dtype != z.dtype or not x.is_floating_point():
            raise TypeError("indexmul operands must have the same floating dtype and device")

        # The adapters know the output size from the atom tensors. Inferring it from
        # gamma.max() would synchronize the GPU and miss trailing isolated atoms.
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

        # Any of the maps can become a gather index in the backward kernels.
        alpha = alpha.contiguous() if alpha is not None else None
        beta = beta.contiguous() if beta is not None else None
        gamma = gamma.contiguous() if gamma is not None else None
        return _indexmul(x, z, alpha, beta, gamma, output_size)

    return indexmul
