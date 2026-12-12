"""
Tiled triton implementation of indexmul. Each program computes one tile of one output row.

For atom-owned output (envsum, featsum), the row is a segment of the pairs sorted by gamma.
The program loops over that atom's neighbors, finding the original pair through the sort
permutation. For pair-owned output (sensesum), the program gathers two rows and contracts
them once: no neighbor loop, CSR table or sorting.

Both kernels load X[BU,BC,BK] and Z[BV,BC,BK] once per pair and inner tile, broadcasting
their product and reducing over K without storing the full pair product. Strides are runtime
arguments because gradients can have strides proportional to the number of atoms or pairs.
Making those strides constexpr would compile a new kernel for every batch size.
"""

from functools import cache
import math

import torch
import triton
import triton.language as tl

from ..registry import IndexMulKernels
from ..utils import _lock_device, csr_pointers_cached
from .autograd_wrapper import _indexmul, _empty_output, indexmul


@triton.jit
def _contract_tile(X, Z, ALPHA, BETA, p, u, v, c, U: tl.constexpr, V: tl.constexpr, C: tl.constexpr, K: tl.constexpr,
                   SX0, SX1, SX2, SX3, SZ0, SZ1, SZ2, SZ3,
                   BU: tl.constexpr, BV: tl.constexpr, BC: tl.constexpr, BK: tl.constexpr, dtype: tl.constexpr):
    """Contract one pair over K. Use 2D tiles for dot products to avoid a costly 4D broadcast."""
    a = p if ALPHA is None else tl.load(ALPHA + p).to(tl.int64)
    b = p if BETA is None else tl.load(BETA + p).to(tl.int64)
    X = X + a * SX0
    Z = Z + b * SZ0
    if BV == 1 and BC == 1:
        acc = tl.zeros((BU,), dtype)
        for inner in range(tl.cdiv(K, BK)):
            k = inner * BK + tl.arange(0, BK)
            xx = tl.load(X + u[:, None] * SX1 + c[:, None] * SX2 + k[None, :] * SX3,
                         mask=(u[:, None] < U) & (k[None, :] < K), other=0).to(dtype)
            zz = tl.load(Z + v * SZ1 + c * SZ2 + k * SZ3, mask=k < K, other=0).to(dtype)
            acc += tl.sum(xx * zz[None, :], axis=1)
        return tl.reshape(acc, (BU, 1, 1))
    if BU == 1 and BC == 1:
        acc = tl.zeros((BV,), dtype)
        for inner in range(tl.cdiv(K, BK)):
            k = inner * BK + tl.arange(0, BK)
            xx = tl.load(X + u * SX1 + c * SX2 + k * SX3, mask=k < K, other=0).to(dtype)
            zz = tl.load(Z + v[:, None] * SZ1 + c[:, None] * SZ2 + k[None, :] * SZ3,
                         mask=(v[:, None] < V) & (k[None, :] < K), other=0).to(dtype)
            acc += tl.sum(zz * xx[None, :], axis=1)
        return tl.reshape(acc, (1, BV, 1))
    acc = tl.zeros((BU, BV, BC), dtype)
    for inner in range(tl.cdiv(K, BK)):
        k = inner * BK + tl.arange(0, BK)
        xx = tl.load(X + u[:, None, None] * SX1 + c[None, :, None] * SX2 + k[None, None, :] * SX3,
                     mask=(u[:, None, None] < U) & (c[None, :, None] < C) & (k[None, None, :] < K), other=0).to(dtype)
        zz = tl.load(Z + v[:, None, None] * SZ1 + c[None, :, None] * SZ2 + k[None, None, :] * SZ3,
                     mask=(v[:, None, None] < V) & (c[None, :, None] < C) & (k[None, None, :] < K), other=0).to(dtype)
        acc += tl.sum(xx[:, None, :, :] * zz[None, :, :, :], axis=3)
    return acc


@triton.jit
def _tile_indices(tile, V: tl.constexpr, C: tl.constexpr, BU: tl.constexpr, BV: tl.constexpr, BC: tl.constexpr):
    nv = tl.cdiv(V, BV)
    nc = tl.cdiv(C, BC)
    u = (tile // (nv * nc)) * BU + tl.arange(0, BU)
    v = ((tile // nc) % nv) * BV + tl.arange(0, BV)
    c = (tile % nc) * BC + tl.arange(0, BC)
    return u, v, c


@triton.jit
def _store(Y, acc, row, u, v, c, U: tl.constexpr, V: tl.constexpr, C: tl.constexpr):
    offsets = row * (U * V * C) + u[:, None, None] * (V * C) + v[None, :, None] * C + c[None, None, :]
    valid = (u[:, None, None] < U) & (v[None, :, None] < V) & (c[None, None, :] < C)
    tl.store(Y + offsets, acc, mask=valid)


@triton.jit(do_not_specialize=["OWNER_BITS", "DEGREE_BITS", "LAYOUT"])
def _atom_owned(X, Z, ALPHA, BETA, Y, STARTS, ORDER,
                U: tl.constexpr, V: tl.constexpr, C: tl.constexpr, K: tl.constexpr,
                SX0, SX1, SX2, SX3, SZ0, SZ1, SZ2, SZ3, OWNER_BITS, DEGREE_BITS, LAYOUT,
                BU: tl.constexpr, BV: tl.constexpr, BC: tl.constexpr, BK: tl.constexpr, LOOP_STAGES: tl.constexpr):
    dtype: tl.constexpr = tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    n_tiles = tl.cdiv(U, BU) * tl.cdiv(V, BV) * tl.cdiv(C, BC)
    pid = tl.program_id(0).to(tl.int64)
    atom = pid // n_tiles
    u, v, c = _tile_indices(pid % n_tiles, V, C, BU, BV, BC)
    acc = tl.zeros((BU, BV, BC), dtype)
    start = tl.load(STARTS + atom)
    stop = tl.load(STARTS + atom + 1)
    for edge in tl.range(start, stop, num_stages=LOOP_STAGES):
        p = tl.load(ORDER + edge)
        acc += _contract_tile(X, Z, ALPHA, BETA, p, u, v, c, U, V, C, K, SX0, SX1, SX2, SX3, SZ0, SZ1, SZ2, SZ3,
                              BU, BV, BC, BK, dtype)
    _store(Y, acc, atom, u, v, c, U, V, C)


@triton.jit(do_not_specialize=["OWNER_BITS", "LAYOUT"])
def _pair_owned(X, Z, ALPHA, BETA, Y,
                U: tl.constexpr, V: tl.constexpr, C: tl.constexpr, K: tl.constexpr,
                SX0, SX1, SX2, SX3, SZ0, SZ1, SZ2, SZ3, OWNER_BITS, LAYOUT,
                BU: tl.constexpr, BV: tl.constexpr, BC: tl.constexpr, BK: tl.constexpr, TILE_MAJOR: tl.constexpr):
    dtype: tl.constexpr = tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    if TILE_MAJOR:
        p = tl.program_id(0).to(tl.int64)
        tile = tl.program_id(1)
    else:
        n_tiles = tl.cdiv(U, BU) * tl.cdiv(V, BV) * tl.cdiv(C, BC)
        pid = tl.program_id(0).to(tl.int64)
        p = pid // n_tiles
        tile = pid % n_tiles
    u, v, c = _tile_indices(tile, V, C, BU, BV, BC)
    acc = _contract_tile(X, Z, ALPHA, BETA, p, u, v, c, U, V, C, K, SX0, SX1, SX2, SX3, SZ0, SZ1, SZ2, SZ3,
                         BU, BV, BC, BK, dtype)
    _store(Y, acc, p, u, v, c, U, V, C)


def _configs(configs, nargs, **kwargs):
    """
    Build the short list of tile shapes from the indexmulkernels sweep on the RTX 5090.

    Three forms occur in the interaction and its adjoints: outer products (two output axes),
    dots (one output axis and K), and single axes. With few owners relative to the number
    of SMs, also try narrower output tiles so there are enough programs to fill the GPU.
    Bound tile volume by 128 float32 registers per thread of one warp, or half that many doubles.

    For atom-owned outer products try software pipelining when there is more than one neighbor
    and the loads fit in the buffer. For pair-owned dots try both grid orders. In tile-major
    order adjacent programs read consecutive pairs, which often share the same atom features.
    """
    args = {**nargs, **kwargs}
    y, k = args["Y"], args["K"]
    axes = [i for i, size in enumerate(y.shape[1:]) if size > 1]
    small = len(y) < 8 * torch.cuda.get_device_properties(y.device).multi_processor_count
    outer = len(axes) >= 2
    dot = len(axes) == 1 and k > 1
    if outer:
        shapes = [(32, 64), (64, 32), (32, 128), (128, 32), (64, 64)]
        if small:
            shapes += [(16, 32), (32, 16)]
    elif dot:
        shapes = [(64,), (128,), (256,)]
        if small:
            shapes.append((32,))
        size = y.shape[axes[0] + 1]
        if size <= 4:
            shapes.append((triton.next_power_of_2(size) // 2,))
    else:
        shapes = [(64,), (128,)]

    budget = 2048 if y.dtype == torch.float64 else 4096
    full_k = triton.next_power_of_2(k)
    candidates = []
    seen = set()
    for shape in shapes:
        blocks = [1, 1, 1]
        for axis, tile in zip(axes, shape):
            blocks[axis] = min(tile, triton.next_power_of_2(y.shape[axis + 1]))
        volume = math.prod(blocks)
        if dot:
            cap = min(256, full_k)
            if args["LAYOUT"] == 15:  # K varies fastest in both operands.
                k_tiles = {min(16, cap), min(32, cap), cap}
                if k <= 32:
                    k_tiles.add(1)
            else:
                k_tiles = {1, cap, min(cap, budget // volume)}
        else:
            k_tiles = {1, min(full_k, budget // volume)}
        for bk in sorted(k_tiles):
            if not bk or volume * bk > budget or (*blocks, bk) in seen:
                continue
            seen.add((*blocks, bk))
            bu, bv, bc = blocks
            tiles = dict(BU=bu, BV=bv, BC=bc, BK=bk)
            for warps in (1, 2):
                if "DEGREE_BITS" in args:
                    # Only an innermost neighbor loop can be pipelined.
                    pipeline = outer and args["DEGREE_BITS"] > 1 and bk >= k and (bu + bv) * bc * bk <= 16 * 32 * warps
                    variants = [dict(LOOP_STAGES=s) for s in ((1, 3) if pipeline else (1,))]
                else:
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
    if kernel is _atom_owned:
        key.append("DEGREE_BITS")
    return triton.autotune(configs=[triton.Config({}, num_warps=w) for w in (1, 2)], key=key,
                           prune_configs_by={"early_config_prune": _configs}, cache_results=True)(kernel)


def _unit_axis(t):
    axes = [a for a in (1, 2, 3) if t.shape[a] > 1]
    return min(axes, key=lambda a: (t.stride(a), -a), default=0)


@_indexmul.register_kernel("cuda")
def _cuda_indexmul(x, z, alpha, beta, gamma, output_size):
    y = _empty_output(x, z, alpha, beta, gamma, output_size)
    if not x.numel() or not z.numel() or not y.numel() or (gamma is not None and not len(gamma)):
        return y.zero_()
    rows, u, v, c = y.shape

    def grid(meta):
        tiles = triton.cdiv(u, meta["BU"]) * triton.cdiv(v, meta["BV"]) * triton.cdiv(c, meta["BC"])
        return (rows, tiles) if meta.get("TILE_MAJOR") else (rows * tiles,)

    # Owner-count buckets span a factor of 16 so batch-size fluctuations rarely trigger retuning.
    # Mean degree determines whether the neighbor loop pipelines, so keep power-of-two buckets there.
    # Ignore strides of length-one axes, which are never used.
    sizes = dict(U=u, V=v, C=c, K=x.shape[-1], OWNER_BITS=rows.bit_length() // 4, LAYOUT=4 * _unit_axis(x) + _unit_axis(z))
    for prefix, operand in (("SX", x), ("SZ", z)):
        for axis, size in enumerate(operand.shape):
            sizes[f"{prefix}{axis}"] = operand.stride(axis) if size > 1 else 0
    with _lock_device(x):
        if gamma is None:
            _autotuner(_pair_owned, x.device)[grid](x, z, alpha, beta, y, **sizes)
        else:
            order, _, starts = csr_pointers_cached(gamma, rows)
            sizes["DEGREE_BITS"] = triton.cdiv(len(gamma), rows).bit_length()
            _autotuner(_atom_owned, x.device)[grid](x, z, alpha, beta, y, starts, order, **sizes)
    return y


triton_indexmul_kernels = IndexMulKernels("triton", indexmul)
