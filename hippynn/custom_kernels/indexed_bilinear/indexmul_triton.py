"""
Tiled Triton implementation of indexmul. Each program owns one tile of one output row,
so it can accumulate all contributions locally and write the result once, without atomics.

The two kernels differ in how they find the pairs contributing to a row. With gamma
(envsum, featsum), indexmul_atom_owned visits one atom's neighbors in sorted order.
Without gamma (sensesum), indexmul_pair_owned skips sorting and the neighbor loop.
Both use the same tile coordinates, contraction and output layout::

    parallel for row, tile in the output grid:
        u, v, c = _tile_indices(tile)             # vectors of length BU, BV, BC
        if atom-owned:
            acc = zeros(BU, BV, BC)
            for p in order[starts[row]:starts[row + 1]]:
                acc += _contract_tile(p, u, v, c)
        else:
            acc = _contract_tile(row, u, v, c)    # row is the pair index
        _store(row, u, v, c, acc)

The choice of kernel is made before launch. Tile sizes are compile-time constants, but
input strides are runtime arguments: transposed gradients can have strides proportional
to the number of atoms or pairs, so specializing on them would recompile for new batches.
"""

from functools import cache
import math

import torch
import triton
import triton.language as tl

from ..registry import IndexMulKernels
from ..utils import _lock_device, csr_pointers_cached
from .autograd_wrapper import _empty_output, wrap_indexmul

try:
    from .indexmul_numba import numba_indexmul
except ImportError:
    numba_indexmul = None  # Use the PyTorch fallback on CPU.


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
    """Return the [BU, BV, BC] tile of sum_k X[a, u, c, k] * Z[b, v, c, k] for pair p."""
    # Select each input row once, before stepping through K in blocks of BK. An absent
    # map means the operand is already in pair order (e.g. sensitivities in envsum).
    a = p if ALPHA is None else tl.load(ALPHA + p).to(tl.int64)
    b = p if BETA is None else tl.load(BETA + p).to(tl.int64)
    X = X + a * SX0
    Z = Z + b * SZ0

    # Dot products (Nov 2026): with just one varying output axis, Triton generated
    # layout conversions through shared memory at each K step of the general 4D path.
    # The 2D products below kept the load layout through the reduction. Revisit these
    # specializations as Triton's layout optimization improves. Tile sizes are constexpr,
    # so only the selected path is compiled. Restore the singleton axes for the caller.

    # U varies: dot each of BU rows of X with the same vector from Z (e.g. sensesum).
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

    # V varies: reuse one vector from X across BV rows of Z (e.g. mixmsg and featsum).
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

    # General case: load [BU, BC, BK] and [BV, BC, BK] once per K block. Zero-fill
    # out-of-bounds loads so a partial final block contributes only its valid terms.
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
        # Broadcast across U and V, keeping channels independent. For K=1 (envsum,
        # angsum) this is just an outer product per channel. No pair product is stored.
        acc += tl.sum(xx[:, None, :, :] * zz[None, :, :, :], axis=3)
    return acc


@triton.jit
def _tile_indices(tile, V: tl.constexpr, C: tl.constexpr, BU: tl.constexpr, BV: tl.constexpr, BC: tl.constexpr):
    """Decode the flat tile number within a row into three vectors of output indices."""
    # The tile grid is [ceil(U/BU), nv, nc], with C tiles varying fastest. The last
    # tile on each axis may extend past the row; loads and stores mask those indices.
    nv = tl.cdiv(V, BV)
    nc = tl.cdiv(C, BC)
    u = (tile // (nv * nc)) * BU + tl.arange(0, BU)
    v = ((tile // nc) % nv) * BV + tl.arange(0, BV)
    c = (tile % nc) * BC + tl.arange(0, BC)
    return u, v, c


@triton.jit
def _store(Y, acc, row, u, v, c, U: tl.constexpr, V: tl.constexpr, C: tl.constexpr):
    """Write the valid part of the accumulated tile into contiguous Y[row, u, v, c]."""
    # Broadcast the same three index vectors used for the operand loads to the shape of acc.
    offsets = row * (U * V * C) + u[:, None, None] * (V * C) + v[None, :, None] * C + c[None, None, :]
    valid = (u[:, None, None] < U) & (v[None, :, None] < V) & (c[None, None, :] < C)
    tl.store(Y + offsets, acc, mask=valid)


@triton.jit(do_not_specialize=["OWNER_BITS", "DEGREE_BITS", "LAYOUT"])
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
    OWNER_BITS,
    DEGREE_BITS,
    LAYOUT,
    BU: tl.constexpr,
    BV: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    LOOP_STAGES: tl.constexpr,
):
    """Sum all pairs with gamma[p] == atom into one tile of that atom's output."""
    # Each atom gets n_tiles consecutive programs, one per disjoint tile of [U, V, C].
    dtype: tl.constexpr = tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    n_tiles = tl.cdiv(U, BU) * tl.cdiv(V, BV) * tl.cdiv(C, BC)
    pid = tl.program_id(0).to(tl.int64)
    atom = pid // n_tiles
    u, v, c = _tile_indices(pid % n_tiles, V, C, BU, BV, BC)

    # STARTS indexes the sorted pairs; ORDER maps each edge back to its original p so
    # neither operand needs to be reordered. An isolated atom stores the initial zeros.
    # LOOP_STAGES > 1 lets Triton overlap later neighbors' loads with this contraction.
    acc = tl.zeros((BU, BV, BC), dtype)
    start = tl.load(STARTS + atom)
    stop = tl.load(STARTS + atom + 1)
    for edge in tl.range(start, stop, num_stages=LOOP_STAGES):
        p = tl.load(ORDER + edge)
        acc += _contract_tile(X, Z, ALPHA, BETA, p, u, v, c, U, V, C, K, SX0, SX1, SX2, SX3, SZ0, SZ1, SZ2, SZ3, BU, BV, BC, BK, dtype)
    _store(Y, acc, atom, u, v, c, U, V, C)


@triton.jit(do_not_specialize=["OWNER_BITS", "LAYOUT"])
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
    OWNER_BITS,
    LAYOUT,
    BU: tl.constexpr,
    BV: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    TILE_MAJOR: tl.constexpr,
):
    """One pair contributes to each row, so no CSR lookup or neighbor reduction is needed."""
    dtype: tl.constexpr = tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    # Both grids cover the same (pair, tile) combinations. Tile-major puts consecutive
    # pairs at the same tile, which can reuse features when pairs share a neighbor.
    # Pair-major puts consecutive tiles of one pair together, reusing that pair's rows.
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


def _generate_autotune_candidates(configs, nargs, **kwargs):
    """
    Choose which configurations Triton should time for this contraction, not the winner.

    A full search over output tiles, reduction tiles, warps and launch order is expensive
    at first use, especially since the adjoints introduce new shapes and strides. The
    indexmulkernels sweep (Oct 2026) measured 18,451 configurations across 62 forward,
    backward and force-training cases on one GPU. Its shortlist kept the best time within
    3.6% of the full search on every measured case. The rules below are based on that
    shortlist, not performance guarantees on other GPUs.

    Triton calls this as early_config_prune. We replace the placeholder configs using
    the actual operands (nargs) and launch parameters (kwargs) on a tuning cache miss.
    """
    args = {**nargs, **kwargs}
    y, k = args["Y"], args["K"]

    # 1. Choose output tiles. Ignore singleton axes: envsum usually tiles U and V
    # (outer product), sensesum tiles U and reduces K (dot), and a scalar times a
    # vector only needs a single output axis. The adjoints can interchange U and V.
    axes = [i for i, size in enumerate(y.shape[1:]) if size > 1]
    outer = len(axes) >= 2
    dot = len(axes) == 1 and k > 1
    # One owner is one output row. Below eight owners per SM, also try splitting each
    # row into more programs with narrower tiles, trading some data reuse for parallelism.
    device = torch.cuda.get_device_properties(y.device)
    small = len(y) < 8 * device.multi_processor_count
    if outer:
        # Try both orientations: a wider U tile reuses more of Z, a wider V tile more of X.
        shapes = [(32, 64), (64, 32), (32, 128), (128, 32), (64, 64)]
        if small:
            shapes += [(16, 32), (32, 16)]
    elif dot:
        shapes = [(64,), (128,), (256,)]
        if small:
            shapes.append((32,))
        size = y.shape[axes[0] + 1]
        if size <= 4:
            # All the normal choices clip to the same width. Splitting even a width-4
            # output into two programs paid off for narrow input layers in the sweep.
            shapes.append((triton.next_power_of_2(size) // 2,))
    else:
        shapes = [(64,), (128,)]

    # 2. Limit BU * BV * BC * BK as a proxy for register pressure. Several measured
    # optima put 128 float32 elements per thread in one warp. Count half as many
    # doubles, and scale with the hardware warp width (e.g. 32 or 64 threads). Use
    # the same tile budget for two warps so we can compare both on the same work.
    elements_per_thread = 64 if y.dtype == torch.float64 else 128
    budget = elements_per_thread * device.warp_size
    full_k = triton.next_power_of_2(k)
    candidates = []
    seen = set()
    for shape in shapes:
        # Clip to power-of-two extents for tl.arange. Untiled axes stay at one,
        # including C when U and V already occupy the two axes of an outer tile.
        blocks = [1, 1, 1]
        for axis, tile in zip(axes, shape):
            blocks[axis] = min(tile, triton.next_power_of_2(y.shape[axis + 1]))
        volume = math.prod(blocks)

        # 3. Choose how much of the K reduction to perform at once. BK=1 is a serial
        # loop; BK >= K reduces the whole dot in one pass. Layout matters because
        # transposing operands in backward can turn a contiguous K into a strided K.
        if dot:
            cap = min(256, full_k)
            if args["LAYOUT"] == 15:  # 4 * 3 + 3: K varies fastest in both operands.
                # BK=16 or 32 won the long contiguous dots: these widths allow vector
                # loads without the cross-thread reduction cost of a very wide tile.
                k_tiles = {min(16, cap), min(32, cap), cap}
                if k <= 32:
                    k_tiles.add(1)
            else:
                # Short strided dots favored either extreme. For long ones also try
                # the widest K tile that fits alongside this particular output tile.
                k_tiles = {1, cap, min(cap, budget // volume)}
        else:
            # K=1 for the measured outer products. Allow blocked K for general indexmul.
            k_tiles = {1, min(full_k, budget // volume)}

        # Several shapes may clip to the same tile. Compile and time each only once.
        for bk in sorted(k_tiles):
            if not bk or volume * bk > budget or (*blocks, bk) in seen:
                continue
            seen.add((*blocks, bk))
            bu, bv, bc = blocks
            tiles = dict(BU=bu, BV=bv, BC=bc, BK=bk)
            # 4. One warp usually won, but two helped on small grids and narrow outputs.
            # Four and eight did not improve on those choices in the sweep.
            for warps in (1, 2):
                if "DEGREE_BITS" in args:  # Atom-owned: tune the neighbor loop.
                    # In Nov 2026 Triton pipelined only the innermost loop, so K must
                    # fit in one pass. With one neighbor there is nothing to overlap.
                    # Three stages helped outer products, but buffering both operands
                    # gets expensive. Limit each stage to 16 input elements per thread.
                    loads_per_neighbor = (bu + bv) * bc * bk
                    load_budget = 16 * device.warp_size * warps
                    pipeline = outer and args["DEGREE_BITS"] > 1 and bk >= k and loads_per_neighbor <= load_budget
                    variants = [dict(LOOP_STAGES=s) for s in ((1, 3) if pipeline else (1,))]
                else:  # Pair-owned: tune the order of (pair, tile) programs instead.
                    # Both orders won on different dots, even with one tile per pair.
                    # Only tile-major uses the second grid dimension, limited to 65535.
                    n_tiles = math.prod(triton.cdiv(n, b) for n, b in zip(y.shape[1:], blocks))
                    variants = [dict(TILE_MAJOR=False)]
                    if dot and n_tiles <= 65535:
                        variants.append(dict(TILE_MAJOR=True))
                candidates.extend(triton.Config({**tiles, **v}, num_warps=warps, num_stages=1) for v in variants)
    return candidates


@cache
def _autotuner(kernel, device):
    # Triton's key does not include the device. Pruning builds the list from the
    # actual sizes but is only invoked when at least two configs are supplied.
    key = ["U", "V", "C", "K", "OWNER_BITS", "LAYOUT"]
    if kernel is indexmul_atom_owned:
        key.append("DEGREE_BITS")
    return triton.autotune(
        configs=[triton.Config({}, num_warps=w) for w in (1, 2)],
        key=key,
        prune_configs_by={"early_config_prune": _generate_autotune_candidates},
        cache_results=True,
    )(kernel)


def _unit_axis(t):
    """Classify the layout within a row by its smallest-stride axis, not necessarily stride one.

    Axis 1 is U (X) or V (Z), 2 is C and 3 is K. Ignore the row index and singleton
    dimensions, whose strides tell us nothing about adjacent loads within a tile.
    Prefer the last axis on ties and return 0 for a scalar row.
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

    # Owner-count buckets span a factor of 16 so batch-size fluctuations rarely trigger retuning.
    # Mean degree determines whether the neighbor loop pipelines, so keep power-of-two buckets there.
    # Encode the two fastest axes as base-4 digits. This separates e.g. a transpose
    # from a contiguous operand without putting batch-dependent strides in the key.
    layout = 4 * _unit_axis(x) + _unit_axis(z)
    sizes = dict(U=u, V=v, C=c, K=x.shape[-1], OWNER_BITS=rows.bit_length() // 4, LAYOUT=layout)
    # Ignore strides of length-one axes, which are never used.
    for prefix, operand in (("SX", x), ("SZ", z)):
        for axis, size in enumerate(operand.shape):
            sizes[f"{prefix}{axis}"] = operand.stride(axis) if size > 1 else 0
    with _lock_device(x):
        if gamma is None:
            _autotuner(indexmul_pair_owned, x.device)[grid](x, z, alpha, beta, y, **sizes)
        else:
            order, _, starts = csr_pointers_cached(gamma, rows)
            sizes["DEGREE_BITS"] = triton.cdiv(len(gamma), rows).bit_length()
            _autotuner(indexmul_atom_owned, x.device)[grid](x, z, alpha, beta, y, starts, order, **sizes)
    return y


indexmul = wrap_indexmul("triton", cpu=numba_indexmul, cuda=triton_indexmul)
triton_indexmul_kernels = IndexMulKernels("triton", indexmul)
