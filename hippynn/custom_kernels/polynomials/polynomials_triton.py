"""
triton implementations of hop_invariants, which evaluate the invariants as polynomials in the tensor features.

"triton" evaluates all polynomials in each program, looping over them. "triton_parallel" evaluates each polynomial
in a separate program, so polynomials are evaluated in parallel. "triton_codegen" specializes a Gluon kernel
to each polynomial table instead of interpreting it.

See :mod:`hippynn.custom_kernels.polynomials.hop_polynomials` for the representation of the polynomials.
"""
import warnings
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from ..utils import _lock_device
from ..registry import PolynomialKernels
from .hop_polynomials import hop_polynomials, polynomial_derivative

# If numba is available, this implementation will default to numba on CPU. If not, use vanilla pytorch.
try:
    from .polynomials_numba import hop_invariants as hop_invariants_alternative
except ImportError:
    from .polynomials_pytorch import calc_invariants as hop_invariants_alternative

if not hasattr(tl, "gather"):
    msg = f"`triton` version {triton.__version__} does not provide `tl.gather`, polynomial kernels require triton>=3.3"
    warnings.warn(msg, stacklevel=2)
    raise ImportError(msg)

PYTORCH_L_MAX = 1  #: hop_invariants uses pytorch up to this l_max, which is faster for these few invariants.


def get_autotune_config():
    # Configs with more threads than points (num_warps * 32 > POINT_BLOCK_SIZE) fail to compile for small bases.
    return [
        triton.Config({"POINT_BLOCK_SIZE": p, "MONOMIAL_BLOCK_SIZE": m}, num_warps=w)
        for p in (128, 256)
        for m in (8, 16, 32)
        for w in (4, 8)
        if w * 32 <= p
    ]


def get_parallel_autotune_config():
    return [
        triton.Config({"POINT_BLOCK_SIZE": p, "MONOMIAL_BLOCK_SIZE": m}, num_warps=p // 32, num_stages=2)
        for p in (32, 64)
        for m in (16, 32)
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
    # point_bucket is deliberately unused, it only separates autotuning of n_points by factors of 4.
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
            terms_index = tl.load(terms_ptr + terms_ids, mask=terms_ids < n_monomials * degree, other=-1)
            terms_index = terms_index.reshape((1, MONOMIAL_BLOCK_SIZE * degree))
            terms_index = terms_index.broadcast_to((POINT_BLOCK_SIZE, MONOMIAL_BLOCK_SIZE * degree))

            # Gather the terms of each monomial, padding (-1) is replaced by 1 so it does not affect the product.
            # The index is clamped so that the gather stays in bounds; padded terms are replaced afterwards.
            # Monomials loaded beyond the end of this polynomial are set to 0.
            terms = tl.gather(x, tl.maximum(terms_index, 0), 1)
            terms = tl.where(terms_index >= 0, terms, 1)
            terms = terms.reshape((POINT_BLOCK_SIZE, MONOMIAL_BLOCK_SIZE, degree))
            terms = tl.where(block * MONOMIAL_BLOCK_SIZE + monomial_ids < size, terms, 0)
            monomials = tl.reduce(terms, 2, prod) * coef
            output += tl.sum(monomials, axis=1)

            batch_start += min(size - block * MONOMIAL_BLOCK_SIZE, MONOMIAL_BLOCK_SIZE)

        tl.store(output_ptr + output_offsets + poly, output, mask=point_mask)


@triton.autotune(configs=get_parallel_autotune_config(), key=["n_monomials", "n_polynomials", "input_size", "degree", "point_bucket"])
@triton.jit
def evaluate_polynomials_parallel_kernel(
    input_ptr,
    coefs_ptr,
    terms_ptr,
    sizes_ptr,
    offsets_ptr,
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
    # As evaluate_polynomials_kernel, but each program evaluates one polynomial on a block of points,
    # starting at its first monomial, offsets[poly].
    monomial_ids = tl.arange(0, MONOMIAL_BLOCK_SIZE)

    x_pid = tl.program_id(0)
    poly = tl.program_id(1)
    x_offsets = x_pid * POINT_BLOCK_SIZE * input_size + tl.arange(0, POINT_BLOCK_SIZE * input_size)
    x = tl.load(input_ptr + x_offsets, mask=x_offsets < n_points * input_size)
    x = x.reshape((POINT_BLOCK_SIZE, input_size))

    point_offsets = x_pid * POINT_BLOCK_SIZE + tl.arange(0, POINT_BLOCK_SIZE)
    point_mask = point_offsets < n_points

    size = tl.load(sizes_ptr + poly)
    start = tl.load(offsets_ptr + poly)
    output = tl.zeros((POINT_BLOCK_SIZE,), dtype=dtype)

    for block in range(tl.cdiv(size, MONOMIAL_BLOCK_SIZE)):
        # Monomials beyond the end of this polynomial are loaded with coefficient 0 and padding terms.
        local_ids = block * MONOMIAL_BLOCK_SIZE + monomial_ids
        coef = tl.load(coefs_ptr + start + local_ids, mask=local_ids < size, other=0)[None, :]

        terms_ids = (start + block * MONOMIAL_BLOCK_SIZE) * degree + tl.arange(0, MONOMIAL_BLOCK_SIZE * degree)
        terms_index = tl.load(terms_ptr + terms_ids, mask=terms_ids < (start + size) * degree, other=-1)
        terms_index = terms_index.reshape((1, MONOMIAL_BLOCK_SIZE * degree))
        terms_index = terms_index.broadcast_to((POINT_BLOCK_SIZE, MONOMIAL_BLOCK_SIZE * degree))

        terms = tl.gather(x, tl.maximum(terms_index, 0), 1)
        terms = tl.where(terms_index >= 0, terms, 1)
        terms = terms.reshape((POINT_BLOCK_SIZE, MONOMIAL_BLOCK_SIZE, degree))
        monomials = tl.reduce(terms, 2, prod) * coef
        output += tl.sum(monomials, axis=1)

    tl.store(output_ptr + point_offsets * n_polynomials + poly, output, mask=point_mask)


def _with_offsets(coefs, terms, sizes, n_input):
    """Adds the index of the first monomial of each polynomial, used by the parallel kernel."""
    return coefs, terms, sizes, n_input, sizes.cumsum(0, dtype=sizes.dtype) - sizes


class EvaluatePolynomials(torch.autograd.Function):
    """
    Evaluates level `level` of a list of polynomial collections, where each level is the derivative
    of the previous one; the backward pass evaluates the next level, so this is differentiable to any order.
    """

    @staticmethod
    def forward(ctx, x, levels, level, mode):
        ctx.save_for_backward(x)
        ctx.levels = levels
        ctx.level = level
        ctx.mode = mode

        # The lock serializes the kernel launch, and the append to levels, which is shared through the cache.
        with _lock_device(x):
            if len(levels) == level:
                levels.append(_with_offsets(*polynomial_derivative(*levels[-1][:4])))
            coefs, terms, sizes, n_input, offsets = levels[level]
            if mode == "codegen":
                return polynomials_codegen.evaluate_polynomials(x, coefs, terms, sizes)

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
            if mode == "parallel":
                grid = lambda META: (triton.cdiv(n_points, META["POINT_BLOCK_SIZE"]), n_polynomials)
                evaluate_polynomials_parallel_kernel[grid](
                    x, coefs, terms, sizes, offsets, output,
                    n_polynomials, n_monomials, input_size, n_points, point_bucket, degree, dtype=dtype,
                )
            else:
                grid = lambda META: (triton.cdiv(n_points, META["POINT_BLOCK_SIZE"]),)
                evaluate_polynomials_kernel[grid](
                    x, coefs, terms, sizes, output,
                    n_polynomials, n_monomials, input_size, n_points, point_bucket, degree, dtype=dtype,
                )
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        if ctx.mode == "codegen":
            # Keep adjacent points contiguous for the generated kernel.
            inputs = torch.cat([x.t(), grad_output.t()]).t()
        else:
            inputs = torch.cat([x, grad_output], dim=1)
        grad_x = EvaluatePolynomials.apply(inputs, ctx.levels, ctx.level + 1, ctx.mode)
        return grad_x, None, None, None


_POLYNOMIAL_CACHE = {}


def _hop_invariants(l_max, n_max, tensor_features, C, mode):
    if tensor_features.device.type == "cpu" or tensor_features.shape[0] == 0 or l_max <= PYTORCH_L_MAX:
        return hop_invariants_alternative(l_max, n_max, tensor_features, C)

    # Polynomials depend on the bases C, which are constant, so they are cached by their storage.
    device, dtype = tensor_features.device, tensor_features.dtype
    key = l_max, n_max, device, dtype, *(c.data_ptr() for c in C)
    if key not in _POLYNOMIAL_CACHE:
        coefs, terms, sizes, n_input = hop_polynomials(l_max, n_max, dict(enumerate(C)))
        # Pad the degree to a power of 2 for the kernel; derivatives keep the same degree.
        degree = terms.shape[1]
        terms = F.pad(terms, (0, triton.next_power_of_2(degree) - degree), value=-1).contiguous()
        polynomials = coefs.to(device, dtype), terms.to(device, torch.int32), sizes.to(device, torch.int32), n_input
        _POLYNOMIAL_CACHE[key] = [_with_offsets(*polynomials)]
    return EvaluatePolynomials.apply(tensor_features, _POLYNOMIAL_CACHE[key], 0, mode)


def hop_invariants(l_max, n_max, tensor_features, C, parallel=False):
    return _hop_invariants(l_max, n_max, tensor_features, C, "parallel" if parallel else "sequential")


def hop_invariants_parallel(l_max, n_max, tensor_features, C):
    return _hop_invariants(l_max, n_max, tensor_features, C, "parallel")


def hop_invariants_codegen(l_max, n_max, tensor_features, C):
    return _hop_invariants(l_max, n_max, tensor_features, C, "codegen")


triton_polynomial_kernels = PolynomialKernels("triton", hop_invariants)
triton_parallel_polynomial_kernels = PolynomialKernels("triton_parallel", hop_invariants_parallel)

if torch.version.hip is None:
    try:
        from . import polynomials_codegen
    except ImportError:
        pass  # Gluon is optional.
    else:
        triton_codegen_polynomial_kernels = PolynomialKernels("triton_codegen", hop_invariants_codegen)
