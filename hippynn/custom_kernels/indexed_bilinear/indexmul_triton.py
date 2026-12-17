"""
triton implementation of indexmul for GPU.

For envsum and featsum we have to sum over the neighbors of each atom. In
this case we sort the pairs according to gamma, and use indexmul_atom_owned.
For sensesum we want a result for each pair, so there is no need to sort the
pairs or loop over neighbors. We use indexmul_pair_owned instead.

In both cases we divide each row of the output into blocks (tiles). Each
triton program computes an entire tile, including the sum over neighbors if
needed. This way we only write the result once and don't need atomic adds.
The two kernels use the same functions to compute the indices, do the inner
or outer product for one pair and store the result, as follows::

    parallel for row, tile in the output grid:
        u, v, c = _tile_indices(tile)             # vectors of length BU, BV, BC
        if gamma is not None:
            acc = zeros(BU, BV, BC)
            for p in order[starts[row]:starts[row + 1]]:
                acc += _contract_tile(p, u, v, c)
        else:
            acc = _contract_tile(row, u, v, c)    # row is the pair index
        _store(Y, acc, row, u, v, c)

We choose which kernel to call in python. The tile sizes are known at compile
time, but we pass in the strides of the inputs. In the backwards pass, for
example, a transpose can give us a stride proportional to the number of atoms
or pairs. We don't want to recompile every time this number changes.
"""

from functools import partial
from itertools import product
import math

import torch
import triton
import triton.language as tl

from ..indexmul_operations import envsum as indexmul_envsum
from ..registry import IndexMulKernels, TensorMessagePassingKernels
from ..tensor_env.tensor_env_pytorch import tensor_envsum
from ..utils import BLOCK_SIZES, _lock_device, csr_pointers_cached, register_autotuner, tuning_parameters
from .autograd_wrapper import _empty_output, wrap_indexmul

try:
    from .indexmul_numba import numba_indexmul as cpu_indexmul
except ImportError:
    try:
        from .indexmul_sparse import sparse_indexmul as cpu_indexmul
    except ImportError:
        cpu_indexmul = None  # Use dense pytorch on the CPU.


@triton.jit
def _contract_tile(
    X,
    Z,
    ALPHA,
    BETA,
    p,
    u,
    v,
    c,
    U: tl.constexpr,
    V: tl.constexpr,
    C: tl.constexpr,
    K: tl.constexpr,
    SX0,
    SX1,
    SX2,
    SX3,
    SZ0,
    SZ1,
    SZ2,
    SZ3,
    BU: tl.constexpr,
    BV: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    dtype: tl.constexpr,
):
    """Computes one (BU, BV, BC) block of the product for pair p, summing over k."""
    # Look up the two rows before looping over blocks of size BK. If we already
    # have one row for each pair, e.g. the sensitivities in envsum, use p directly.
    a = p if ALPHA is None else tl.load(ALPHA + p).to(tl.int64)
    b = p if BETA is None else tl.load(BETA + p).to(tl.int64)
    X = X + a * SX0
    Z = Z + b * SZ0

    # For transposed inputs, k times the stride can exceed 32 bits even for small K.
    SX3 = tl.cast(SX3, tl.int64)
    SZ3 = tl.cast(SZ3, tl.int64)

    # Note (Nov 2026): For inner products with only one index varying in the
    # output tile, we found that triton changed the layout of the 4-dimensional
    # product below via shared memory for every block of k. With a 2-dimensional
    # product it kept the original layout throughout the sum. We may not need
    # these two special cases in future versions of triton.
    #
    # Since the block sizes are constexpr, we only compile one of the three cases.
    # In the first two cases we put the length-one axes back in before returning.

    # For sensesum, for example, we multiply each of BU rows of X by the same
    # vector of features from Z and sum over the features.
    if BV == 1 and BC == 1:
        acc = tl.zeros((BU,), dtype)
        for inner in range(tl.cdiv(K, BK)):
            k = inner * BK + tl.arange(0, BK)
            xx = tl.load(X + u[:, None] * SX1 + c[:, None] * SX2 + k[None, :] * SX3, mask=(u[:, None] < U) & (k[None, :] < K), other=0).to(
                dtype
            )
            zz = tl.load(Z + v * SZ1 + c * SZ2 + k * SZ3, mask=k < K, other=0).to(dtype)
            acc += tl.sum(xx * zz[None, :], axis=1)
        return tl.reshape(acc, (BU, 1, 1))

    # For mixmsg and featsum, we instead multiply each of BV rows of Z by
    # the same vector of sensitivities from X and sum over the sensitivities.
    if BU == 1 and BC == 1:
        acc = tl.zeros((BV,), dtype)
        for inner in range(tl.cdiv(K, BK)):
            k = inner * BK + tl.arange(0, BK)
            xx = tl.load(X + u * SX1 + c * SX2 + k * SX3, mask=k < K, other=0).to(dtype)
            zz = tl.load(Z + v[:, None] * SZ1 + c[:, None] * SZ2 + k[None, :] * SZ3, mask=(v[:, None] < V) & (k[None, :] < K), other=0).to(
                dtype
            )
            acc += tl.sum(zz * xx[None, :], axis=1)
        return tl.reshape(acc, (1, BV, 1))

    # In the general case we need (BU, BC, BK) elements of X and (BV, BC, BK)
    # elements of Z. Use zeros for any missing elements in the last block.
    acc = tl.zeros((BU, BV, BC), dtype)
    for inner in range(tl.cdiv(K, BK)):
        k = inner * BK + tl.arange(0, BK)
        xx = tl.load(
            X + u[:, None, None] * SX1 + c[None, :, None] * SX2 + k[None, None, :] * SX3,
            mask=(u[:, None, None] < U) & (c[None, :, None] < C) & (k[None, None, :] < K),
            other=0,
        ).to(dtype)
        zz = tl.load(
            Z + v[:, None, None] * SZ1 + c[None, :, None] * SZ2 + k[None, None, :] * SZ3,
            mask=(v[:, None, None] < V) & (c[None, :, None] < C) & (k[None, None, :] < K),
            other=0,
        ).to(dtype)
        # For each c we take the outer product over u and v and sum over k.
        # For envsum and angsum, K = 1, so we are just adding up outer products
        # without storing an intermediate tensor for every pair.
        acc += tl.sum(xx[:, None, :, :] * zz[None, :, :, :], axis=3)
    return acc


@triton.jit
def _tile_indices(tile, V: tl.constexpr, C: tl.constexpr, BU: tl.constexpr, BV: tl.constexpr, BC: tl.constexpr):
    """Computes the u, v and c indices for one tile of the output."""
    # We number the tiles within each row as if they were a (ceil(U/BU), nv, nc)
    # array, with c varying fastest. We mask out indices past the end of the
    # array when loading the inputs and storing the result.
    nv = tl.cdiv(V, BV)
    nc = tl.cdiv(C, BC)
    u = (tile // (nv * nc)) * BU + tl.arange(0, BU)
    v = ((tile // nc) % nv) * BV + tl.arange(0, BV)
    c = (tile % nc) * BC + tl.arange(0, BC)
    return u, v, c


@triton.jit
def _store(Y, acc, row, u, v, c, U: tl.constexpr, V: tl.constexpr, C: tl.constexpr):
    """Stores the part of the tile which falls within the output array."""
    # Use the same indices as for X and Z. Unlike the inputs, Y is always contiguous.
    offsets = row * (U * V * C) + u[:, None, None] * (V * C) + v[None, :, None] * C + c[None, None, :]
    valid = (u[:, None, None] < U) & (v[None, :, None] < V) & (c[None, None, :] < C)
    tl.store(Y + offsets, acc, mask=valid)


def _indexmul_configs(atom):
    # Vary all four axes independently. Include tiny tiles for layers with
    # only a few features, up to the single precision budget on 64 lanes.
    configs = []
    for u, v, c, k in product(BLOCK_SIZES, repeat=4):
        volume = u * v * c * k
        if volume > 128 * 64:
            continue
        for w in (1, 2, 4, 8):
            if w >= 4 and volume < 16 * w:
                continue
            for mode in (1, 2, 3) if atom else (False, True):
                blocks = dict(BU=u, BV=v, BC=c, BK=k)
                blocks["LOOP_STAGES" if atom else "TILE_MAJOR"] = mode
                configs.append(triton.Config(blocks, num_warps=w, num_stages=1))
    return configs


def _prune_indexmul(configs, named_args, *, atom, **kwargs):
    """Prune by tile volume, shape and the reduction and memory layout.

    The October 2026 indexmulkernels sweep measured 18,451 configurations
    over 62 forward, backward and double-backward cases. Replaying the short
    list against those times kept a configuration within 3.7% of the best
    for each case. The best choices may differ on other GPUs.
    """
    args = {**named_args, **kwargs}
    y, k = args["Y"], args["K"]
    level, warp_size, small_grid = tuning_parameters(y)
    contiguous = args["LAYOUT"] == 15  # 4 * 3 + 3: K varies fastest in both operands.
    sizes = y.shape[1:]
    axes = [i for i, n in enumerate(sizes) if n > 1]
    outer = len(axes) >= 2
    dot = len(axes) == 1 and k > 1
    limits = tuple(map(triton.next_power_of_2, sizes))
    full_k = triton.next_power_of_2(k)
    # Compare different warp counts at the same tile volume.
    budget = (64 if y.dtype == torch.float64 else 128) * warp_size

    def shape(m, n=1):
        # Tile the first two nontrivial output axes, e.g. U and V for
        # envsum but just V for featsum. Only "full" splits all three.
        blocks = [1, 1, 1]
        for axis, width in zip(axes, (m, n)):
            blocks[axis] = min(width, limits[axis])
        return tuple(blocks)

    # For "off" prefer the first suitable tile. For "fast" keep the short
    # list. With "moderate" vary the warp count and program order separately.
    # Each entry specifies (output shape, K block, warps, pipeline or tile-major).
    if outer:
        m, n = (sizes[i] for i in axes[:2])
        # Span the shorter axis for reuse. Also try blocking the other way.
        wide = [shape(32, 128), shape(128, 32)]
        if n <= 32 and m > n:
            wide.reverse()
        shapes = [*wide, shape(32, 64), shape(64, 32)]
        tiles = [(blocks, 1, 1, True) for blocks in shapes]
        if min(m, n) <= 4:
            # For very small products, prefer two warps without pipelining.
            tiles.insert(0 if m * n <= 256 else 1, (shape(128, 128), 1, 2, False))
        moderate = {*shapes, shape(64, 64)}
        if warp_size > 32:
            moderate.update(shape(u, v) for u, v in ((32, 256), (64, 128), (128, 64), (256, 32)))
        if small_grid or level == "full":
            moderate.update((shape(16, 32), shape(32, 16)))
    elif dot:
        moderate = {shape(64), shape(128), shape(256)}
        if small_grid or level == "full":
            moderate.add(shape(32))
        if atom:
            # Span the output for short neighbor lists. For wide outputs
            # or 32 or more neighbors, prefer more parallelism instead.
            width = sizes[axes[0]]
            widths = (128, 64) if width <= 128 and args["DEGREE_BITS"] <= 5 else (64, 128)
            tiles = [(shape(m), 256, 1, False) for m in widths]
            tiles.append((shape(32), 256, 2, False))
            if width <= 4:
                # Even a narrow layer can benefit from splitting in two.
                half = shape(limits[axes[0]] // 2)
                tiles.append((half, 256, 1, False))
                moderate.add(half)
        elif contiguous and k > 4:
            # K varies fastest in both operands. Try vector loads over 16
            # or 32 elements, or reducing as much of K as fits at once.
            tiles = [(shape(64), 32, 1, True), (shape(64), 16, 1, True), (shape(128), 16, 1, True), (shape(64), 256, 1, False)]
        else:
            # For short or strided K compare a sequential sum with a parallel
            # reduction, preferring the sequential sum for short K.
            warps = (2, 1) if k <= 4 else (1, 2)
            sequential = [(shape(256), 1, w, False) for w in warps]
            parallel = [(shape(128), 256, 1, False), (shape(256), 256, 1, True)]
            tiles = sequential + parallel if k <= 16 else parallel + sequential
    else:
        tiles = [(shape(128), 1, 1, False), (shape(64), 1, 2, False)]
        moderate = {shape(64), shape(128)}

    def alternate_mode(blocks, bk, w):
        if not atom:
            return dot
        # Pipeline the neighbor loop when K fits in one block and
        # there's room for another pair of input tiles.
        u, v, c = blocks
        loads = (u + v) * c * bk
        pipeline = outer and args["DEGREE_BITS"] > 1 and bk >= k and loads <= 16 * warp_size * w
        return 3 if pipeline else 1

    plain = 1 if atom else False
    fast = set()
    for blocks, bk, w, alternate in tiles:
        bk = min(bk, full_k, budget // math.prod(blocks))
        if bk:
            mode = alternate_mode(blocks, bk, w) if alternate else plain
            fast.add((blocks, bk, w, mode))
            if level == "off":
                break

    choices = []
    for config in configs:
        params = config.kwargs
        u, v, c, bk = params["BU"], params["BV"], params["BC"], params["BK"]
        if u > limits[0] or v > limits[1] or c > limits[2] or bk > full_k:
            continue
        blocks = u, v, c
        volume = u * v * c * bk
        if volume > budget:
            continue
        w = config.num_warps
        mode = params["LOOP_STAGES" if atom else "TILE_MAJOR"]
        if (blocks, bk, w, mode) in fast:
            choices.append(config)
        elif level == "full" and 2 * volume >= warp_size * w:
            choices.append(config)
        elif level in ("moderate", "full") and blocks in moderate:
            # Keep small tiles even when they fall below the half-warp
            # cutoff for the exhaustive search. Only try four warps if
            # each lane has at least eight elements to work on.
            if w > 4 or (w == 4 and (mode != plain or volume < 32 * warp_size)):
                continue
            if mode != plain and mode != alternate_mode(blocks, bk, w):
                continue
            if dot and contiguous:
                if bk in (16, 32, min(256, full_k)) or (k <= 32 and bk == 1):
                    choices.append(config)
            elif bk == 1 or bk == min(256, full_k, budget // (u * v * c)):
                choices.append(config)
    return choices


@register_autotuner
@triton.autotune(
    configs=_indexmul_configs(atom=True),
    key=("U", "V", "C", "K", "ATOM_COUNT_BUCKET", "LAYOUT", "DEGREE_BITS"),
    prune_configs_by={"early_config_prune": partial(_prune_indexmul, atom=True)},
    cache_results=True,
)
@triton.jit(do_not_specialize=["N_ROWS", "ATOM_COUNT_BUCKET", "DEGREE_BITS", "LAYOUT"])
def indexmul_atom_owned(
    X,
    Z,
    ALPHA,
    BETA,
    Y,
    STARTS,
    ORDER,
    N_ROWS,
    U: tl.constexpr,
    V: tl.constexpr,
    C: tl.constexpr,
    K: tl.constexpr,
    SX0,
    SX1,
    SX2,
    SX3,
    SZ0,
    SZ1,
    SZ2,
    SZ3,
    ATOM_COUNT_BUCKET,
    DEGREE_BITS,
    LAYOUT,
    BU: tl.constexpr,
    BV: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    LOOP_STAGES: tl.constexpr,
):
    """Computes indexmul with a sum over neighbors, as in envsum and featsum."""
    dtype: tl.constexpr = tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    n_tiles = tl.cdiv(U, BU) * tl.cdiv(V, BV) * tl.cdiv(C, BC)
    # Each group of n_tiles tasks calculates the result for one atom. Usually
    # each program has just one task. On large grids we stride by the grid size.
    n_tasks = N_ROWS.to(tl.int64) * n_tiles
    for task in range(tl.program_id(0).to(tl.int64), n_tasks, tl.num_programs(0).to(tl.int64)):
        atom = task // n_tiles
        u, v, c = _tile_indices(task % n_tiles, V, C, BU, BV, BC)

        # STARTS gives the first pair for this atom in the sorted list. We use ORDER
        # to look up the original pair number rather than sorting X and Z as well.
        # If the atom has no neighbors, start == stop and we store zeros.
        # With LOOP_STAGES > 1, triton can start loading data for the next neighbor
        # while we are still computing the contribution of this one.
        acc = tl.zeros((BU, BV, BC), dtype)
        start = tl.load(STARTS + atom)
        stop = tl.load(STARTS + atom + 1)
        for edge in tl.range(start, stop, num_stages=LOOP_STAGES):
            p = tl.load(ORDER + edge)
            acc += _contract_tile(X, Z, ALPHA, BETA, p, u, v, c, U, V, C, K, SX0, SX1, SX2, SX3, SZ0, SZ1, SZ2, SZ3, BU, BV, BC, BK, dtype)
        _store(Y, acc, atom, u, v, c, U, V, C)


@register_autotuner
@triton.autotune(
    configs=_indexmul_configs(atom=False),
    key=("U", "V", "C", "K", "PAIR_COUNT_BUCKET", "LAYOUT"),
    prune_configs_by={"early_config_prune": partial(_prune_indexmul, atom=False)},
    cache_results=True,
)
@triton.jit(do_not_specialize=["N_ROWS", "PAIR_COUNT_BUCKET", "LAYOUT"])
def indexmul_pair_owned(
    X,
    Z,
    ALPHA,
    BETA,
    Y,
    N_ROWS,
    U: tl.constexpr,
    V: tl.constexpr,
    C: tl.constexpr,
    K: tl.constexpr,
    SX0,
    SX1,
    SX2,
    SX3,
    SZ0,
    SZ1,
    SZ2,
    SZ3,
    PAIR_COUNT_BUCKET,
    LAYOUT,
    BU: tl.constexpr,
    BV: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    TILE_MAJOR: tl.constexpr,
):
    """Computes indexmul for each pair separately, as in sensesum."""
    dtype: tl.constexpr = tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    n_tiles = tl.cdiv(U, BU) * tl.cdiv(V, BV) * tl.cdiv(C, BC)
    n_tasks = N_ROWS.to(tl.int64) * n_tiles
    for task in range(tl.program_id(0).to(tl.int64), n_tasks, tl.num_programs(0).to(tl.int64)):
        # We can number the tasks two ways. If we vary the pair index first,
        # nearby pairs with the same neighbor may reuse its features. If we vary
        # the tile index first, nearby programs use the same pair of input rows.
        if TILE_MAJOR:
            p = task % N_ROWS
            tile = task // N_ROWS
        else:
            p = task // n_tiles
            tile = task % n_tiles
        u, v, c = _tile_indices(tile, V, C, BU, BV, BC)
        acc = _contract_tile(X, Z, ALPHA, BETA, p, u, v, c, U, V, C, K, SX0, SX1, SX2, SX3, SZ0, SZ1, SZ2, SZ3, BU, BV, BC, BK, dtype)
        _store(Y, acc, p, u, v, c, U, V, C)


def _unit_axis(t):
    """
    Returns the index of the axis with the smallest stride within one row.
    The stride need not be one, e.g. for a transpose in the backwards pass.

    Axis 1 is U for X and V for Z, axis 2 is C and axis 3 is K. We ignore axes
    of length one since we never use their strides. If two strides are equal
    we prefer the last axis. For a single number per row we return 0.
    """
    axes = [a for a in (1, 2, 3) if t.shape[a] > 1]
    return min(axes, key=lambda a: (t.stride(a), -a), default=0)


# HIP requires grid size times threads per program to be less than 2**32
# along each axis. Allow for up to eight 64-lane waves per program.
_MAX_PROGRAMS = (2**32 - 1) // (8 * 64)


def triton_indexmul(x, z, alpha, beta, gamma, output_size):
    y = _empty_output(x, z, alpha, beta, gamma, output_size)
    if not x.numel() or not z.numel() or not y.numel() or (gamma is not None and not len(gamma)):
        return y.zero_()
    rows, u, v, c = y.shape

    def grid(meta):
        tiles = triton.cdiv(u, meta["BU"]) * triton.cdiv(v, meta["BV"]) * triton.cdiv(c, meta["BC"])
        return (min(rows * tiles, _MAX_PROGRAMS),)

    # We don't want to repeat the autotuning for small changes in batch size.
    # Group the numbers of atoms or pairs by factors of 16, and the mean numbers
    # of neighbors by factors of two, since the latter affect the neighbor loop.
    # Each input has four possible values of _unit_axis. Combining them this way
    # distinguishes e.g. a transpose from a contiguous input without including
    # the actual strides, which can depend on batch size.
    layout = 4 * _unit_axis(x) + _unit_axis(z)
    count_bucket = rows.bit_length() // 4
    sizes = dict(N_ROWS=rows, U=u, V=v, C=c, K=x.shape[-1], LAYOUT=layout)
    # The stride along an axis of length one is immaterial.
    for prefix, operand in (("SX", x), ("SZ", z)):
        for axis, size in enumerate(operand.shape):
            sizes[f"{prefix}{axis}"] = operand.stride(axis) if size > 1 else 0
    with _lock_device(x):
        if gamma is None:
            indexmul_pair_owned[grid](x, z, alpha, beta, y, PAIR_COUNT_BUCKET=count_bucket, **sizes)
        else:
            order, _, starts = csr_pointers_cached(gamma, rows)
            sizes["DEGREE_BITS"] = triton.cdiv(len(gamma), rows).bit_length()
            indexmul_atom_owned[grid](x, z, alpha, beta, y, starts, order, ATOM_COUNT_BUCKET=count_bucket, **sizes)
    return y


indexmul = wrap_indexmul("triton", cpu=cpu_indexmul, cuda=triton_indexmul)
triton_indexmul_kernels = IndexMulKernels("triton", indexmul)

# Select the triton implementation here, independently of USE_INDEXMUL_KERNELS.
triton_envsum = partial(indexmul_envsum, indexmul=indexmul)
triton_indexmul_tensor_kernels = TensorMessagePassingKernels("triton_indexmul", partial(tensor_envsum, envsum=triton_envsum))
