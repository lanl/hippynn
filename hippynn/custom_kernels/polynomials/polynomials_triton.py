"""
triton implementations of hop_invariants for GPU.

We have one point for each combination of atom and feature indices. In the
"triton" implementation each program loops over all the polynomials for a
block of points. In "triton_parallel" we use a separate program for each
polynomial in the block. In "triton_codegen" we write out the polynomials
explicitly in the kernel rather than looking up coefficients and indices.

See :mod:`hippynn.custom_kernels.polynomials.hop_polynomials` for the notation.
"""

import warnings
from functools import cache, partial
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from ..registry import PolynomialKernels
from .autograd_wrapper import get_polynomial_levels, wrap_polynomials

# If numba is available, this implementation will default to numba on CPU. If not, use vanilla pytorch.
try:
    from .polynomials_numba import hop_invariants as hop_invariants_alternative
except ImportError:
    from .polynomials_pytorch import calc_invariants as hop_invariants_alternative

if not hasattr(tl, "gather"):
    msg = f"`triton` version {triton.__version__} does not provide `tl.gather`, polynomial kernels require triton>=3.3"
    raise ImportError(msg)

PYTORCH_L_MAX = 1  #: For l_max at or below this value there are so few invariants that pytorch is faster.


def get_autotune_config():
    # For small bases we have had compilation errors if there are more
    # threads than points in a block (num_warps * 32 > POINT_BLOCK_SIZE).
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
    # We have padded the columns of the inputs and the monomial indices to powers
    # of two. We only use point_bucket for autotuning, so we don't have to repeat
    # the timings unless the number of points crosses a power of four.
    monomial_ids = tl.arange(0, MONOMIAL_BLOCK_SIZE)[None, :, None]

    # Each program evaluates all polynomials on a block of points.
    x_pid = tl.program_id(0)
    x_offsets = x_pid * POINT_BLOCK_SIZE * input_size + tl.arange(0, POINT_BLOCK_SIZE * input_size)
    x = tl.load(input_ptr + x_offsets, mask=x_offsets < n_points * input_size)
    x = x.reshape((POINT_BLOCK_SIZE, input_size))

    point_offsets = x_pid * POINT_BLOCK_SIZE + tl.arange(0, POINT_BLOCK_SIZE)
    point_mask = point_offsets < n_points
    output_offsets = point_offsets * n_polynomials

    batch_start = 0  # Index of the first monomial in this block.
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

            # Look up the factors of each monomial. Don't use -1 as an index!
            # We read the zeroth component instead and replace it by 1, so the
            # padding doesn't affect the product. For any extra monomials at the
            # end of the block we want the whole product to be zero.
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
    # As in evaluate_polynomials_kernel, except that we compute only one
    # polynomial for this block of points. Its first monomial is at offsets[poly].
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
        # In the last block, use a coefficient of zero for any extra monomials.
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


@cache
def _gather_table(terms, sizes):
    """Pads the monomial indices to a power of two and computes the starting index of each polynomial."""
    degree = terms.shape[1]
    terms = F.pad(terms, (0, triton.next_power_of_2(degree) - degree), value=-1).to(torch.int32).contiguous()
    sizes = sizes.to(torch.int32)
    offsets = sizes.cumsum(0, dtype=sizes.dtype) - sizes
    return terms, sizes, offsets


def evaluate_polynomials(x, coefs, terms, sizes, parallel=False):
    """Evaluates the polynomials at each point, optionally in parallel over polynomials as well as points."""
    terms, sizes, offsets = _gather_table(terms, sizes)
    n_points, n_input = x.shape
    (n_polynomials,) = sizes.shape
    n_monomials, degree = terms.shape

    input_size = max(triton.next_power_of_2(n_input), 4)  # tl.gather fails to compile for fewer than four columns.
    x = F.pad(x, (0, input_size - n_input)).contiguous()
    output = x.new_empty((n_points, n_polynomials))
    dtype = tl.float64 if x.dtype == torch.float64 else tl.float32
    point_bucket = 4 ** (n_points.bit_length() // 2)
    if parallel:
        grid = lambda META: (triton.cdiv(n_points, META["POINT_BLOCK_SIZE"]), n_polynomials)
        evaluate_polynomials_parallel_kernel[grid](
            x,
            coefs,
            terms,
            sizes,
            offsets,
            output,
            n_polynomials,
            n_monomials,
            input_size,
            n_points,
            point_bucket,
            degree,
            dtype=dtype,
        )
    else:
        grid = lambda META: (triton.cdiv(n_points, META["POINT_BLOCK_SIZE"]),)
        evaluate_polynomials_kernel[grid](
            x,
            coefs,
            terms,
            sizes,
            output,
            n_polynomials,
            n_monomials,
            input_size,
            n_points,
            point_bucket,
            degree,
            dtype=dtype,
        )
    return output


_sequential = wrap_polynomials(evaluate_polynomials)
_parallel = wrap_polynomials(partial(evaluate_polynomials, parallel=True))


def _hop_invariants(l_max, n_max, tensor_features, C, evaluate):
    if tensor_features.device.type == "cpu" or tensor_features.shape[0] == 0 or l_max <= PYTORCH_L_MAX:
        return hop_invariants_alternative(l_max, n_max, tensor_features, C)
    levels = get_polynomial_levels(l_max, n_max, tensor_features, C)
    return evaluate(tensor_features, levels, 0)


def hop_invariants(l_max, n_max, tensor_features, C, parallel=False):
    return _hop_invariants(l_max, n_max, tensor_features, C, _parallel if parallel else _sequential)


def hop_invariants_parallel(l_max, n_max, tensor_features, C):
    return _hop_invariants(l_max, n_max, tensor_features, C, _parallel)


triton_polynomial_kernels = PolynomialKernels("triton", hop_invariants)
triton_parallel_polynomial_kernels = PolynomialKernels("triton_parallel", hop_invariants_parallel)

if torch.version.hip is None:
    try:
        from . import polynomials_codegen
    except ImportError as error:
        warnings.warn(f"Could not import triton_codegen polynomial kernels: {error}", stacklevel=2)
    else:
        _codegen = wrap_polynomials(polynomials_codegen.evaluate_polynomials)

        def hop_invariants_codegen(l_max, n_max, tensor_features, C):
            return _hop_invariants(l_max, n_max, tensor_features, C, _codegen)

        triton_codegen_polynomial_kernels = PolynomialKernels("triton_codegen", hop_invariants_codegen)
