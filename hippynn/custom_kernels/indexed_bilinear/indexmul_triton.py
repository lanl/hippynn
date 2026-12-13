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
    numba_indexmul = None  # If numba is unavailable, use pytorch on the CPU.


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


def _generate_autotune_candidates(configs, nargs, **kwargs):
    """
    Generates the list of configurations to try when autotuning indexmul.

    Trying all combinations of block sizes, numbers of warps and orders of the
    programs takes quite a while. Also, the sizes and strides we need in the
    backwards pass are generally different from those in the forward pass.

    In Oct 2026 we tested 18,451 configurations for 62 examples of forward,
    backwards and double-backwards passes in indexmulkernels. On the GPU used
    for those tests, we could restrict the search as described below and still
    come within 3.6% of the best time in each case. Of course, the best choices
    may be different on other GPUs.

    We use triton's ``early_config_prune`` to do this. Rather than starting with
    all possible configurations and eliminating most of them, we make the list
    using the actual arguments to the kernel (nargs and kwargs).
    """
    args = {**nargs, **kwargs}
    y, k = args["Y"], args["K"]

    # 1. Block sizes for the output. In envsum we take an outer product, so
    # we need blocks in both U and V. In sensesum we take an inner product
    # over K and only need blocks in U. In the backwards pass the roles of U
    # and V can be interchanged. Ignore any axes of length one.
    axes = [i for i, size in enumerate(y.shape[1:]) if size > 1]
    outer = len(axes) >= 2
    dot = len(axes) == 1 and k > 1
    # For fewer than 2048 atoms (or pairs), also try smaller blocks so we have
    # more work to do in parallel. Use OWNER_BITS rather than the exact number
    # of rows so every batch with the same autotuning key gets the same choices.
    small = args["OWNER_BITS"] < 3
    if outer:
        # Increasing BU lets us reuse more of Z, and increasing BV lets us reuse more of X.
        shapes = [(32, 64), (64, 32), (32, 128), (128, 32), (64, 64)]
        if small:
            shapes += [(16, 32), (32, 16)]
    elif dot:
        shapes = [(64,), (128,), (256,)]
        if small:
            shapes.append((32,))
        size = y.shape[axes[0] + 1]
        if size <= 4:
            # Normally all the block sizes would be reduced to the same value here.
            # For input layers with as few as four features, we found it was sometimes
            # faster to divide even these four features between two programs.
            shapes.append((triton.next_power_of_2(size) // 2,))
    else:
        shapes = [(64,), (128,)]

    # 2. Limit BU * BV * BC * BK so we don't use too many registers. For several
    # of the cases we tested, the best choice was one warp with 128 single precision
    # numbers per thread. Allow half as many for double precision. The number of
    # threads per warp can be 32 or 64. Use the same limit for two warps so that
    # we can compare one and two warps for the same block sizes.
    device = torch.cuda.get_device_properties(y.device)
    elements_per_thread = 64 if y.dtype == torch.float64 else 128
    budget = elements_per_thread * device.warp_size
    full_k = triton.next_power_of_2(k)
    candidates = []
    seen = set()
    for shape in shapes:
        # tl.arange requires powers of two. There is no advantage to larger blocks
        # once we cover the whole axis. If we divide both U and V into blocks, we
        # compute just one value of c at a time.
        blocks = [1, 1, 1]
        for axis, tile in zip(axes, shape):
            blocks[axis] = min(tile, triton.next_power_of_2(y.shape[axis + 1]))
        volume = math.prod(blocks)

        # 3. How much of the inner product do we compute at once? With BK = 1
        # we sum over k sequentially, whereas for BK >= K we do the entire sum
        # in one step. Which is faster depends in part on whether the elements
        # are contiguous in k, which can change in the backwards pass.
        if dot:
            cap = min(256, full_k)
            if args["LAYOUT"] == 15:  # 4 * 3 + 3: K varies fastest in both operands.
                # For long inner products with contiguous inputs we found BK = 16
                # or 32 was fastest. We can still use vector loads without having to
                # add up partial sums from as many threads as for larger values of BK.
                k_tiles = {min(16, cap), min(32, cap), cap}
                if k <= 32:
                    k_tiles.add(1)
            else:
                # For short inner products with non-contiguous inputs either extreme
                # worked well. For long ones also try the largest BK that fits with
                # the block sizes we have chosen for the output.
                k_tiles = {1, cap, min(cap, budget // volume)}
        else:
            # K = 1 for the outer products we tested, but indexmul also allows K > 1.
            k_tiles = {1, min(full_k, budget // volume)}

        # After reducing the block sizes we may have duplicates. Only try each once.
        for bk in sorted(k_tiles):
            if not bk or volume * bk > budget or (*blocks, bk) in seen:
                continue
            seen.add((*blocks, bk))
            bu, bv, bc = blocks
            tiles = dict(BU=bu, BV=bv, BC=bc, BK=bk)
            # 4. One warp was usually fastest, although two sometimes helped for
            # small grids or few output features. Four and eight did not help in our tests.
            for warps in (1, 2):
                if "DEGREE_BITS" in args:  # Sum over neighbors.
                    # As of Nov 2026, triton could only pipeline the innermost loop.
                    # To overlap loads for successive neighbors we therefore need BK >= K
                    # and more than one neighbor. Three stages helped for outer products,
                    # but we need storage for both inputs at each stage. Allow up to 16
                    # input elements per thread per stage.
                    loads_per_neighbor = (bu + bv) * bc * bk
                    load_budget = 16 * device.warp_size * warps
                    pipeline = outer and args["DEGREE_BITS"] > 1 and bk >= k and loads_per_neighbor <= load_budget
                    variants = [dict(LOOP_STAGES=s) for s in ((1, 3) if pipeline else (1,))]
                else:  # One result per pair.
                    # We found examples of inner products where each order was faster,
                    # even with only one tile per pair. With TILE_MAJOR we use the second
                    # grid dimension for the tiles, so we can have at most 65535 of them.
                    n_tiles = math.prod(triton.cdiv(n, b) for n, b in zip(y.shape[1:], blocks))
                    variants = [dict(TILE_MAJOR=False)]
                    if dot and n_tiles <= 65535:
                        variants.append(dict(TILE_MAJOR=True))
                candidates.extend(triton.Config({**tiles, **v}, num_warps=warps, num_stages=1) for v in variants)
    return candidates


@cache
def _autotuner(kernel, device):
    # Keep a separate autotuner for each device, since triton doesn't include
    # the device in its key. We need at least two configurations here for triton
    # to call _generate_autotune_candidates and get the actual list.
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
    sizes = dict(U=u, V=v, C=c, K=x.shape[-1], OWNER_BITS=rows.bit_length() // 4, LAYOUT=layout)
    # The stride along an axis of length one is immaterial.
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
