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
from ..triton_autotune import WIDE_TILES, autotune
from ..utils import _lock_device, csr_pointers_cached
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


def _fast_tiles(sizes, k, atom, contiguous):
    """Output tile on the active axes, K tile, warps and whether to pipeline or use tile-major order."""
    if len(sizes) >= 2:
        # Outer products: cover the shorter axis if possible, and reuse the
        # other input across a long tile. Also try blocking the other way.
        m, n = sizes[:2]
        wide = (128, 32) if n <= 32 and m > n else (32, 128)
        yield wide, 1, 2 if min(m, n) <= 4 else 1, m * n > 256
        yield (32, 64), 1, 1, True
        yield (64, 32), 1, 1, True
        yield wide, 1, 2, False
    elif not sizes or k == 1:
        yield (128,), 1, 1, False
        yield (64,), 1, 2, False
    elif contiguous:
        # K varies fastest in both operands. Use vector loads over 16 or 32
        # elements, except when K is so short we can just loop over it.
        if k <= 4:
            yield (256,), 1, 2, False
            yield (128,), 4, 1, True
        else:
            yield (64,), 32, 1, True
            yield (128,), 16, 1, True
            yield (64,), 256, 1, False
            yield (128,), 32, 2, False
    elif atom:
        # Strided K, summing over neighbors: fill the tile budget. For very
        # narrow layers try splitting even the few output features in two.
        yield (64,), 256, 1, False
        yield (128,), 256, 1, False
        yield (32,), 256, 2, False
        if sizes[0] <= 4:
            yield (triton.next_power_of_2(sizes[0]) // 2,), 256, 1, False
    else:
        # Strided K, one result per pair: compare a sequential sum with a
        # parallel reduction, preferring the sequential sum for short K.
        if k <= 16:
            yield (256,), 1, 1, False
            yield (256,), 256, 1, True
        else:
            yield (128,), 256, 1, True
            yield (256,), 1, 1, False
        yield (128,), 256, 1, False
        yield (128,), 1, 2, False


def _indexmul_configs(kernel, args, level, warp_size, small_grid):
    """
    Try the short list first, then widen the search for moderate and full.

    The October 2026 indexmulkernels sweep measured 18,451 configurations
    over 62 forward, backward and double-backward cases. Replaying the short
    list against those times kept a configuration within 3.7% of the best
    for each case. The best choices may differ on other GPUs.
    """
    y, k = args["Y"], args["K"]
    atom = kernel is indexmul_atom_owned
    contiguous = args["LAYOUT"] == 15  # 4 * 3 + 3: K varies fastest in both operands.
    axes = [i for i, n in enumerate(y.shape[1:]) if n > 1]
    sizes = [y.shape[i + 1] for i in axes]
    outer = len(axes) >= 2
    dot = len(axes) == 1 and k > 1
    full_k = triton.next_power_of_2(k)

    # Limit BU * BV * BC * BK to 128 single precision numbers per thread
    # of one warp. Use the same tiles when comparing different warp counts.
    budget = (64 if y.dtype == torch.float64 else 128) * warp_size

    def output_blocks(shape):
        blocks = [1, 1, 1]
        for axis, tile in zip(axes, shape):
            blocks[axis] = min(tile, triton.next_power_of_2(y.shape[axis + 1]))
        return blocks

    def configs(blocks, bk, warps, alternate, full=False):
        bu, bv, bc = blocks
        tiles = dict(BU=bu, BV=bv, BC=bc, BK=bk)
        if atom:
            # With three stages we can start loading the inputs for the next
            # neighbor while computing the contribution of this one. Since
            # triton pipelines the innermost loop, we want all of K to fit in
            # one block. We also need room to store the extra input values.
            # With "full" we try all three stage counts for each block size.
            loads = (bu + bv) * bc * bk
            pipeline = outer and args["DEGREE_BITS"] > 1 and bk >= k and loads <= 16 * warp_size * warps
            stages = (1, 2, 3) if full else (3 if alternate and pipeline else 1,)
            for s in stages:
                yield triton.Config(dict(tiles, LOOP_STAGES=s), num_warps=warps, num_stages=1)
        else:
            # Tile-major order uses the second grid dimension for output tiles.
            n_tiles = math.prod(triton.cdiv(n, b) for n, b in zip(y.shape[1:], blocks))
            if full and n_tiles <= 65535:
                orders = (False, True)
            else:
                orders = (alternate and dot and n_tiles <= 65535,)
            for tile_major in orders:
                yield triton.Config(dict(tiles, TILE_MAJOR=tile_major), num_warps=warps, num_stages=1)

    for shape, bk, warps, alternate in _fast_tiles(sizes, k, atom, contiguous):
        blocks = output_blocks(shape)
        bk = min(bk, full_k, budget // math.prod(blocks))
        if bk:
            yield from configs(blocks, bk, warps, alternate)
    if level in ("off", "fast"):
        return

    if level == "full":
        # Wide research sweep. Vary all axes independently, including C.
        options = [range(min(8, (n - 1).bit_length()) + 1) for n in (*y.shape[1:], k)]
        for powers in product(*options):
            volume = 1 << sum(powers)
            if volume > budget:
                continue
            *blocks, bk = (1 << power for power in powers)
            for warps in (1, 2, 4, 8):
                if 2 * volume >= warp_size * warps:
                    yield from configs(blocks, bk, warps, False, full=True)

    # Moderate: explore shape, warp count and program order independently.
    # Keep these choices even in the full sweep: very small tiles can fall
    # below the half-a-warp cutoff above.
    if outer:
        shapes = [(32, 64), (64, 32), (32, 128), (128, 32), (64, 64)]
        if warp_size > 32:
            shapes.extend(WIDE_TILES)
        if small_grid or level == "full":
            shapes += [(16, 32), (32, 16)]
    elif dot:
        shapes = [(64,), (128,), (256,)]
        if small_grid or level == "full":
            shapes.append((32,))
        if sizes[0] <= 4:
            shapes.append((triton.next_power_of_2(sizes[0]) // 2,))
    else:
        shapes = [(64,), (128,)]

    for shape in shapes:
        blocks = output_blocks(shape)
        limit = min(full_k, budget // math.prod(blocks))
        if not limit:
            continue
        if dot and contiguous:
            k_tiles = {min(b, full_k) for b in (16, 32, 256)}
            if k <= 32:
                k_tiles.add(1)
        else:
            k_tiles = {1, limit}
            if dot:
                k_tiles.add(min(256, full_k))
        for bk in sorted(k_tiles):
            if bk <= limit:
                for warps in (1, 2):
                    yield from configs(blocks, bk, warps, False)
                    yield from configs(blocks, bk, warps, True)
                # More warps can help fill the GPU when the number of resident
                # blocks is limiting. Try one order for tiles with enough work
                # to give each of the four warps at least eight elements per lane.
                if math.prod(blocks) * bk >= 4 * warp_size * 8:
                    yield from configs(blocks, bk, 4, False)


@autotune(configs=_indexmul_configs, key=("U", "V", "C", "K", "ATOM_COUNT_BUCKET", "LAYOUT", "DEGREE_BITS"), owners="Y")
@triton.jit(do_not_specialize=["ATOM_COUNT_BUCKET", "DEGREE_BITS", "LAYOUT"])
def indexmul_atom_owned(
    X,
    Z,
    ALPHA,
    BETA,
    Y,
    STARTS,
    ORDER,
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
    # Consecutive groups of n_tiles programs each calculate the result for one atom.
    dtype: tl.constexpr = tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    n_tiles = tl.cdiv(U, BU) * tl.cdiv(V, BV) * tl.cdiv(C, BC)
    pid = tl.program_id(0).to(tl.int64)
    atom = pid // n_tiles
    u, v, c = _tile_indices(pid % n_tiles, V, C, BU, BV, BC)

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


@autotune(configs=_indexmul_configs, key=("U", "V", "C", "K", "PAIR_COUNT_BUCKET", "LAYOUT"), owners="Y")
@triton.jit(do_not_specialize=["PAIR_COUNT_BUCKET", "LAYOUT"])
def indexmul_pair_owned(
    X,
    Z,
    ALPHA,
    BETA,
    Y,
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
    # We can number the programs two ways. If we vary the pair index first,
    # nearby pairs with the same neighbor may reuse its features. If we vary
    # the tile index first, nearby programs use the same pair of input rows.
    if TILE_MAJOR:
        p = tl.program_id(0).to(tl.int64)
        tile = tl.program_id(1)
    else:
        n_tiles = tl.cdiv(U, BU) * tl.cdiv(V, BV) * tl.cdiv(C, BC)
        pid = tl.program_id(0).to(tl.int64)
        p = pid // n_tiles
        tile = pid % n_tiles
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


def triton_indexmul(x, z, alpha, beta, gamma, output_size):
    y = _empty_output(x, z, alpha, beta, gamma, output_size)
    if not x.numel() or not z.numel() or not y.numel() or (gamma is not None and not len(gamma)):
        return y.zero_()
    rows, u, v, c = y.shape

    def grid(meta):
        tiles = triton.cdiv(u, meta["BU"]) * triton.cdiv(v, meta["BV"]) * triton.cdiv(c, meta["BC"])
        return (rows, tiles) if meta.get("TILE_MAJOR") else (rows * tiles,)

    # We don't want to repeat the autotuning for small changes in batch size.
    # Group the numbers of atoms or pairs by factors of 16, and the mean numbers
    # of neighbors by factors of two, since the latter affect the neighbor loop.
    # Each input has four possible values of _unit_axis. Combining them this way
    # distinguishes e.g. a transpose from a contiguous input without including
    # the actual strides, which can depend on batch size.
    layout = 4 * _unit_axis(x) + _unit_axis(z)
    count_bucket = rows.bit_length() // 4
    sizes = dict(U=u, V=v, C=c, K=x.shape[-1], LAYOUT=layout)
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
