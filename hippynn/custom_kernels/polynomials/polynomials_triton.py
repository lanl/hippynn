"""
triton implementation of hop_invariants, which evaluates the invariants as polynomials in the tensor features.

See :mod:`hippynn.custom_kernels.polynomials.hop_polynomials` for the representation of the polynomials.
"""
import warnings
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from ..autograd_wrapper import _lock_device
from ..registry import PolynomialKernels
from .hop_polynomials import hop_polynomials, polynomial_derivative
from .polynomials_pytorch import calc_invariants as hop_invariants_alternative

if not hasattr(tl, "gather"):
    msg = f"`triton` version {triton.__version__} does not provide `tl.gather`, polynomial kernels require triton>=3.3"
    warnings.warn(msg, stacklevel=2)
    raise ImportError(msg)

# hop_invariants with l_max at most this use the pytorch implementation, which is faster for these few invariants.
PYTORCH_L_MAX = 1


def get_autotune_config():
    return [
        triton.Config({"POINT_BLOCK_SIZE": p, "MONOMIAL_BLOCK_SIZE": m}, num_warps=w)
        for p in (64, 128, 256)
        for m in (8, 16, 32)
        for w in (4, 8)
    ]


@triton.jit
def prod(x, y):
    return x * y


@triton.autotune(configs=get_autotune_config(), key=["n_monomials", "input_size", "degree", "point_bucket"])
@triton.jit
def evaluate_polynomials_kernel(
    input_ptr,
    coefs_ptr,
    terms_ptr,
    sizes_ptr,
    output_ptr,
    n_polynomials: tl.constexpr,
    n_monomials: tl.constexpr,
    input_size: tl.constexpr,
    n_points,
    point_bucket,
    degree: tl.constexpr,
    POINT_BLOCK_SIZE: tl.constexpr,
    MONOMIAL_BLOCK_SIZE: tl.constexpr,
    dtype: tl.constexpr = tl.float32,
):
    # input_size and degree are the (power of 2) number of columns of input and terms.
    # point_bucket is unused, it only separates autotuning of n_points by factors of 4.
    monomial_ids = tl.arange(0, MONOMIAL_BLOCK_SIZE)[None, :, None]

    # Each program evaluates all polynomials on a block of points.
    x_pid = tl.program_id(0)
    x_offsets = x_pid * POINT_BLOCK_SIZE * input_size + tl.arange(0, POINT_BLOCK_SIZE * input_size)
    x = tl.load(input_ptr + x_offsets, mask=x_offsets < n_points * input_size)
    x = x.reshape((POINT_BLOCK_SIZE, input_size))

    point_offsets = x_pid * POINT_BLOCK_SIZE + tl.arange(0, POINT_BLOCK_SIZE)
    point_mask = point_offsets < n_points
    output_offsets = point_offsets * n_polynomials

    batch_start = 0  # index of the first monomial of the current block of monomials.
    for poly in range(n_polynomials):
        size = tl.load(sizes_ptr + poly)
        output = tl.zeros((POINT_BLOCK_SIZE,), dtype=dtype)

        for block in range(tl.cdiv(size, MONOMIAL_BLOCK_SIZE)):
            coef_ids = batch_start + tl.arange(0, MONOMIAL_BLOCK_SIZE)
            coef = tl.load(coefs_ptr + coef_ids, mask=coef_ids < n_monomials)[None, :]

            terms_ids = batch_start * degree + tl.arange(0, MONOMIAL_BLOCK_SIZE * degree)
            terms_index = tl.load(terms_ptr + terms_ids, mask=terms_ids < n_monomials * degree)
            terms_index = terms_index.reshape((1, MONOMIAL_BLOCK_SIZE * degree))
            terms_index = terms_index.broadcast_to((POINT_BLOCK_SIZE, MONOMIAL_BLOCK_SIZE * degree))

            # Gather the terms of each monomial, padding (-1) is replaced by 1 so it does not affect the product.
            # Monomials loaded beyond the end of this polynomial are set to 0.
            terms = tl.gather(x, terms_index, 1)
            terms = tl.where(terms_index >= 0, terms, 1)
            terms = terms.reshape((POINT_BLOCK_SIZE, MONOMIAL_BLOCK_SIZE, degree))
            terms = tl.where(block * MONOMIAL_BLOCK_SIZE + monomial_ids < size, terms, 0)
            monomials = tl.reduce(terms, 2, prod) * coef
            output += tl.sum(monomials, axis=1)

            batch_start += min(size - block * MONOMIAL_BLOCK_SIZE, MONOMIAL_BLOCK_SIZE)

        tl.store(output_ptr + output_offsets + poly, output, mask=point_mask)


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

        if len(levels) == level:
            coefs, terms, sizes, n_input = levels[-1]
            levels.append(pad_terms(*polynomial_derivative(coefs, terms, sizes, n_input)))
        coefs, terms, sizes, n_input = levels[level]
        n_points, _ = x.shape
        (n_polynomials,) = sizes.shape
        n_monomials, degree = terms.shape

        input_size = max(triton.next_power_of_2(n_input), 4)  # tl.gather fails to compile on smaller axes.
        x = F.pad(x, (0, input_size - n_input)).contiguous()
        output = x.new_empty((n_points, n_polynomials))

        dtype = tl.float32
        if x.dtype == torch.float64:
            dtype = tl.float64

        point_bucket = 4 ** (n_points.bit_length() // 2)
        grid = lambda META: (triton.cdiv(n_points, META["POINT_BLOCK_SIZE"]),)
        with _lock_device(x):
            evaluate_polynomials_kernel[grid](
                x, coefs, terms, sizes, output,
                n_polynomials, n_monomials, input_size, n_points, point_bucket, degree, dtype=dtype,
            )
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        grad_x = EvaluatePolynomials.apply(torch.cat([x, grad_output], dim=1), ctx.levels, ctx.level + 1)
        return grad_x, None, None


def pad_terms(coefs, terms, sizes, n_input):
    # Pad the degree to a power of 2 for the kernel.
    degree = terms.shape[1]
    terms = F.pad(terms, (0, triton.next_power_of_2(degree) - degree), value=-1).contiguous()
    return coefs, terms, sizes, n_input


_POLYNOMIAL_CACHE = {}


def get_polynomial_levels(l_max, n_max, C, device, dtype):
    # Polynomials depend on the bases C, which are constant, so they are cached by their storage
    # (like resort_pairs_cached, this assumes the bases are not overwritten in place).
    key = l_max, n_max, device, dtype, *(c.data_ptr() for c in C)
    if key not in _POLYNOMIAL_CACHE:
        coefs, terms, sizes, n_input = hop_polynomials(l_max, n_max, dict(enumerate(C)))
        polynomials = coefs.to(device, dtype), terms.to(device, torch.int32), sizes.to(device, torch.int32), n_input
        _POLYNOMIAL_CACHE[key] = [pad_terms(*polynomials)]
    return _POLYNOMIAL_CACHE[key]


def hop_invariants(l_max, n_max, tensor_features, C):
    if tensor_features.device.type == "cpu" or tensor_features.shape[0] == 0 or l_max <= PYTORCH_L_MAX:
        return hop_invariants_alternative(l_max, n_max, tensor_features, C)
    levels = get_polynomial_levels(l_max, n_max, C, tensor_features.device, tensor_features.dtype)
    return EvaluatePolynomials.apply(tensor_features, levels, 0)


triton_polynomial_kernels = PolynomialKernels("triton", hop_invariants)
