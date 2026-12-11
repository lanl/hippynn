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


@torch.library.custom_op("hippynn::indexmul", mutates_args=())
def _indexmul(x: Tensor, z: Tensor, alpha: Tensor | None, beta: Tensor | None,
              gamma: Tensor | None, output_size: int | None) -> Tensor:
    return pytorch_indexmul(x, z, alpha, beta, gamma, output_size)


@_indexmul.register_fake
def _empty_output(x, z, alpha, beta, gamma, output_size):
    rows = output_size if gamma is not None else (len(x) if alpha is None else len(alpha))
    return x.new_empty((rows, x.shape[1], z.shape[1], x.shape[2]))


def _setup_context(ctx, inputs, output):
    x, z, alpha, beta, gamma, _ = inputs
    ctx.save_for_backward(x, z, alpha, beta, gamma)


def _backward(ctx, grad):
    x, z, alpha, beta, gamma = ctx.saved_tensors
    dx = dz = None
    if ctx.needs_input_grad[0]:
        dx = _indexmul(grad.transpose(2, 3), z.transpose(1, 3), gamma, beta, alpha, x.shape[0]).transpose(2, 3)
    if ctx.needs_input_grad[1]:
        dz = _indexmul(grad.permute(0, 2, 3, 1), x.transpose(1, 3), gamma, alpha, beta, z.shape[0]).transpose(2, 3)
    return dx, dz, None, None, None, None


_indexmul.register_autograd(_backward, setup_context=_setup_context)


def indexmul(x, z, alpha, beta, gamma=None, output_size=None):
    """Check metadata before entering the kernels. As for envsum, indices must be in bounds."""
    if x.ndim != 4 or z.ndim != 4 or x.shape[2:] != z.shape[2:]:
        raise ValueError("Expected x[N,U,C,K] and z[M,V,C,K] with matching C and K")
    if x.device != z.device or x.dtype != z.dtype or not x.is_floating_point():
        raise TypeError("indexmul operands must have the same floating dtype and device")
    if gamma is not None and (output_size is None or output_size < 0):
        raise ValueError("An indexed output requires a non-negative output_size")
    n_pairs = len(alpha) if alpha is not None else len(x)
    if beta is None and len(z) != n_pairs:
        raise ValueError("Pair-indexed operands must have the same number of rows")
    for index in (alpha, beta, gamma):
        if index is not None:
            if index.shape != (n_pairs,) or index.device != x.device or index.dtype not in (torch.int32, torch.int64):
                raise ValueError("Expected one integer index per pair on the operand device")
    # Any of the maps can become a gather index in the backward kernels.
    alpha, beta, gamma = (i.contiguous() if i is not None else None for i in (alpha, beta, gamma))
    return _indexmul(x, z, alpha, beta, gamma, output_size)
