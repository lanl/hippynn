"""
triton implementation of envsum custom kernels for GPU.
"""

from itertools import product

import torch
import triton
import triton.language as tl
from ..triton_autotune import WIDE_TILES, autotune
from ..utils import resort_pairs_cached
from ..registry import MessagePassingKernels

# If numba is available, this implementation will default to numba on CPU. If not, use vanilla pytorch.
try:
    from .env_numba import new_envsum as envsum_alternative, new_sensesum as sensesum_alternative, new_featsum as featsum_alternative
except ImportError:
    # Load backup implementation for CPU tensors.
    from .env_pytorch import envsum as envsum_alternative, sensesum as sensesum_alternative, featsum as featsum_alternative


def _env_tiles(kernel, sens, feat, level, warp_size, small_grid):
    """Yield (sensitivity block, feature block, warps), preferred tile first."""
    # In envsum we can compute all the features for a few sensitivities at
    # a time, or vice versa. In the backwards pass we sum over features in
    # sensesum and over sensitivities in featsum. Thus even for the same
    # layer we may want three different block sizes.

    # In the input layer there are often very few features, so we can
    # work on more sensitivities at a time.
    if feat <= 16:
        if kernel is featsum_kernel:
            # With one warp we don't have to add partial sums from different warps.
            yield (16 if sens <= 32 else 256), 16, 1
        yield 256, 16, 2
        yield 256, 16, 1
        yield 16, 16, 1
    elif kernel is envsum_kernel:
        # Outer product. Span the features for reuse, but keep a square
        # tile for layers with many features and sensitivities.
        if feat > 128:
            yield 64, 64, 2
        yield 32, 128, 1
        yield 32, 128, 2
        yield 16, 128, 1
        yield 64, 64, 2
    elif kernel is sensesum_kernel:
        # Reduce over contiguous features. Short chunks allow us to work
        # on many sensitivities in parallel without large reductions.
        if sens <= 32:
            yield 32, 128, 1
        yield 64, 16, 1
        yield 128, 16, 1
        yield 64, 32, 1
        yield 32, 128, 1
    else:
        # featsum reduces over strided sensitivities. Use wider feature
        # blocks so neighboring threads can load adjacent elements.
        if sens <= 32:
            yield 32, 128, 1
        yield 64, 32, 1
        yield 32, 64, 1
        yield 32, 128, 1

    if level == "moderate":
        # Compare the same tile at different amounts of work per thread.
        for s, f in ((32, 32), (32, 64), (64, 32), (64, 64), (128, 32), (32, 128)):
            yield s, f, 1
            yield s, f, 2
            if min(s, sens) * min(f, feat) >= 4 * warp_size * 8:
                yield s, f, 4
        if warp_size > 32:
            for s, f in WIDE_TILES:
                yield s, f, 1
        if small_grid:
            # Splitting a reduction axis doesn't increase the number of programs.
            if kernel is not featsum_kernel:
                yield 16, 32, 1
            if kernel is not sensesum_kernel:
                yield 32, 16, 1
    elif level == "full":
        # Include the original four- and eight-warp configurations as well.
        yield from product((16, 32, 64, 128, 256), (16, 32, 64, 128, 256), (1, 2, 4, 8))


def _env_configs(kernel, args, level, warp_size, small_grid):
    sens, feat = args["sens_size"], args["feat_size"]
    budget = (64 if args["dtype"] == tl.float64 else 128) * warp_size
    for s, f, w in _env_tiles(kernel, sens, feat, level, warp_size, small_grid):
        s = min(s, triton.next_power_of_2(sens))
        f = min(f, triton.next_power_of_2(feat))
        if s * f <= budget * w:
            yield triton.Config(dict(SENS_BLOCK_SIZE=s, FEAT_BLOCK_SIZE=f), num_warps=w, num_stages=2)


@autotune(configs=_env_configs, key=("sens_size", "feat_size", "ATOM_COUNT_BUCKET"), owners="atom_ids_ptr")
@triton.jit(do_not_specialize=["ATOM_COUNT_BUCKET"])
def envsum_kernel(
    out_env_ptr,
    sens_ptr,
    feat_ptr,
    psecond_ptr,
    atom_ids_ptr,
    atom_starts_ptr,
    atom_size,
    sens_size: tl.constexpr,
    feat_size: tl.constexpr,
    ATOM_COUNT_BUCKET,
    SENS_BLOCK_SIZE: tl.constexpr,
    FEAT_BLOCK_SIZE: tl.constexpr,
    dtype: tl.constexpr = tl.float32,
):
    atom_id = tl.program_id(axis=0)
    sens_id = tl.program_id(axis=1)
    feat_id = tl.program_id(axis=2)

    valid_atom_id = atom_id < atom_size

    start = tl.load(atom_starts_ptr + atom_id, mask=valid_atom_id, other=0)
    end = tl.load(atom_starts_ptr + atom_id + 1, mask=valid_atom_id, other=0)
    target_id = tl.load(atom_ids_ptr + atom_id, mask=valid_atom_id, other=0)

    sens_block_ids = tl.arange(0, SENS_BLOCK_SIZE) + (sens_id * SENS_BLOCK_SIZE)
    feat_block_ids = tl.arange(0, FEAT_BLOCK_SIZE) + (feat_id * FEAT_BLOCK_SIZE)
    env_block_ids = sens_block_ids[:, None] * feat_size + feat_block_ids[None, :]

    valid_sens = sens_block_ids < sens_size
    valid_feat = feat_block_ids < feat_size
    valid_env = valid_sens[:, None] & valid_feat[None, :]

    tmp = tl.zeros((SENS_BLOCK_SIZE, FEAT_BLOCK_SIZE), dtype=dtype)

    for ind in range(start, end):
        # [SENS_BLOCK_SIZE,], coming from the pair sensitivity
        s = tl.load(sens_ptr + (ind * sens_size) + sens_block_ids, mask=valid_sens, other=0.0)
        atom2_id = tl.load(psecond_ptr + ind)
        # [FEAT_BLOCK_SIZE,], coming from the neighbor feature
        feat = tl.load(feat_ptr + (atom2_id * feat_size) + feat_block_ids, mask=valid_feat, other=0.0)
        # temp_mat and tmp is [SENS_BLOCK_SIZE, FEAT_BLOCK_SIZE]
        temp_mat = s[:, None] * feat[None, :]
        tmp = tmp + temp_mat

    atom_offset = target_id * sens_size * feat_size

    # TODO: use sparsity of sensitivities to reduce workload? (see numba envsum implementation)
    tl.store(out_env_ptr + atom_offset + env_block_ids, tmp, mask=valid_env)


def envsum_triton(sensitivities, features, pair_first, pair_second, atom_ids, atom_starts, out_env=None):
    n_pairs, n_nu = sensitivities.shape
    n_atom, n_feat = features.shape
    (n_atom_with_pairs,) = atom_ids.shape

    if out_env is None:
        out_env = torch.zeros((n_atom, n_nu, n_feat), dtype=features.dtype, device=features.device)

    dtype = tl.float32
    if features.dtype == torch.float64:
        dtype = tl.float64

    grid = lambda META: (n_atom_with_pairs, triton.cdiv(n_nu, META["SENS_BLOCK_SIZE"]), triton.cdiv(n_feat, META["FEAT_BLOCK_SIZE"]))

    envsum_kernel[grid](
        out_env,
        sensitivities.contiguous(),
        features.contiguous(),
        pair_second.contiguous(),
        atom_ids,
        atom_starts,
        n_atom_with_pairs,
        n_nu,
        n_feat,
        ATOM_COUNT_BUCKET=n_atom_with_pairs.bit_length() // 4,
        dtype=dtype,
    )
    return out_env


def envsum(sense, features, pfirst, psecond):
    if sense.device == torch.device("cpu"):
        return envsum_alternative(sense, features, pfirst, psecond)
    _, atom1_ids, atom1_starts, pfirst, (sense, psecond) = resort_pairs_cached(pfirst, [sense, psecond], features.shape[0])
    return envsum_triton(sense, features, pfirst, psecond, atom1_ids, atom1_starts, out_env=None)


@autotune(configs=_env_configs, key=("sens_size", "feat_size", "PAIR_COUNT_BUCKET"), owners="out_sense_ptr")
@triton.jit(do_not_specialize=["PAIR_COUNT_BUCKET"])
def sensesum_kernel(
    out_sense_ptr,
    env_ptr,
    feat_ptr,
    pfirst_ptr,
    psecond_ptr,
    pair_size,
    sens_size: tl.constexpr,
    feat_size: tl.constexpr,
    PAIR_COUNT_BUCKET,
    SENS_BLOCK_SIZE: tl.constexpr,
    FEAT_BLOCK_SIZE: tl.constexpr,
    dtype: tl.constexpr = tl.float32,
):
    pair_id = tl.program_id(axis=0)
    sense_id = tl.program_id(axis=1)
    num_feat_blocks: tl.constexpr = tl.cdiv(feat_size, FEAT_BLOCK_SIZE)
    valid_pair = pair_id < pair_size

    first = tl.load(pfirst_ptr + pair_id, mask=valid_pair, other=0)
    second = tl.load(psecond_ptr + pair_id, mask=valid_pair, other=0)

    sens_block_ids = tl.arange(0, SENS_BLOCK_SIZE) + (sense_id * SENS_BLOCK_SIZE)
    feat_block_ids = tl.arange(0, FEAT_BLOCK_SIZE)

    valid_sens = sens_block_ids < sens_size

    tmp = tl.zeros((SENS_BLOCK_SIZE,), dtype=dtype)
    for feat_id in range(num_feat_blocks):
        valid_feat = feat_block_ids < feat_size
        env_block_ids = sens_block_ids[:, None] * feat_size + feat_block_ids[None, :]
        valid_env = valid_sens[:, None] & valid_feat[None, :]
        # [SENS_BLOCK_SIZE, FEAT_BLOCK_SIZE]
        env = tl.load(env_ptr + (first * sens_size * feat_size) + env_block_ids, mask=valid_env, other=0.0)
        # [FEAT_BLOCK_SIZE, ]
        feat = tl.load(feat_ptr + (second * feat_size) + feat_block_ids, mask=valid_feat, other=0.0)
        # TODO: Here we use outer product followed by sum b/c built-in triton dot needs batches and FP<64.
        # Can we make this better then?
        # For future reference:
        """
        type_f32: tl.constexpr = tl.float32
        type_check: tl.constexpr = (dtype == type_f32)
        if type_check:
            res = tl.dot(env, feat[:, None])
        else:
            res = tl.sum(env * feat[None, :], axis=1)
        """
        tmp += tl.sum(env * feat[None, :], axis=1)
        # increment the feat block id
        feat_block_ids += FEAT_BLOCK_SIZE
    # TODO: use sparsity of sensitivities to reduce workload? (see numba envsum implementation)
    tl.store(out_sense_ptr + (pair_id * sens_size) + sens_block_ids, tmp, mask=valid_sens)


def sensesum(env, features, pair_first, pair_second, out_sense=None):
    if env.device == torch.device("cpu"):
        return sensesum_alternative(env, features, pair_first, pair_second)

    _, n_nu, _ = env.shape
    n_atom, n_feat = features.shape
    n_pairs = len(pair_first)

    if out_sense is None:
        out_sense = torch.zeros((n_pairs, n_nu), dtype=features.dtype, device=features.device)

    dtype = tl.float32
    if features.dtype == torch.float64:
        dtype = tl.float64

    grid = lambda META: (n_pairs, triton.cdiv(n_nu, META["SENS_BLOCK_SIZE"]))
    sensesum_kernel[grid](
        out_sense,
        env.contiguous(),
        features.contiguous(),
        pair_first.contiguous(),
        pair_second.contiguous(),
        n_pairs,
        n_nu,
        n_feat,
        PAIR_COUNT_BUCKET=n_pairs.bit_length() // 4,
        dtype=dtype,
    )
    return out_sense


@autotune(configs=_env_configs, key=("sens_size", "feat_size", "ATOM_COUNT_BUCKET"), owners="atom2_ids_ptr")
@triton.jit(do_not_specialize=["ATOM_COUNT_BUCKET"])
def featsum_kernel(
    out_feat,
    env_ptr,
    sens_ptr,
    pfirst_ptr,
    psecond_ptr,
    atom2_ids_ptr,
    atom2_starts_ptr,
    atom_size,
    sens_size: tl.constexpr,
    feat_size: tl.constexpr,
    ATOM_COUNT_BUCKET,
    SENS_BLOCK_SIZE: tl.constexpr,
    FEAT_BLOCK_SIZE: tl.constexpr,
    dtype: tl.constexpr = tl.float32,
):
    atom_id = tl.program_id(axis=0)
    feat_id = tl.program_id(axis=1)
    num_sense_blocks: tl.constexpr = tl.cdiv(sens_size, SENS_BLOCK_SIZE)
    valid_atom = atom_id < atom_size

    start = tl.load(atom2_starts_ptr + atom_id, mask=valid_atom, other=0)
    end = tl.load(atom2_starts_ptr + atom_id + 1, mask=valid_atom, other=0)
    target_id = tl.load(atom2_ids_ptr + atom_id, mask=valid_atom, other=0)

    feat_block_ids = tl.arange(0, FEAT_BLOCK_SIZE) + (feat_id * FEAT_BLOCK_SIZE)

    valid_feat = feat_block_ids < feat_size

    tmp = tl.zeros((FEAT_BLOCK_SIZE,), dtype=dtype)

    for ind in range(start, end):
        sens_block_ids = tl.arange(0, SENS_BLOCK_SIZE)
        for sense_id in range(num_sense_blocks):
            valid_sens = sens_block_ids < sens_size
            # [SENS_BLOCK_SIZE,], coming from the pair sensitivity
            sense = tl.load(sens_ptr + (ind * sens_size) + sens_block_ids, mask=valid_sens, other=0.0)
            atom1_ind = tl.load(pfirst_ptr + ind)
            # [SENS_BLOCK_SIZE, FEAT_BLOCK_SIZE]
            env_block_ids = sens_block_ids[:, None] * feat_size + feat_block_ids[None, :]
            valid_env = valid_sens[:, None] & valid_feat[None, :]
            env = tl.load(env_ptr + (atom1_ind * sens_size * feat_size) + env_block_ids, mask=valid_env, other=0.0)
            # temp_mat and tmp is [FEAT_BLOCK_SIZE,]
            temp_mat = tl.sum(env * sense[:, None], axis=0)
            tmp = tmp + temp_mat
            # increment the sense block id
            sens_block_ids += SENS_BLOCK_SIZE
    tl.store(out_feat + (target_id * feat_size) + feat_block_ids, tmp, mask=valid_feat)


def featsum_triton(env, sense, pair_first, pair_second, atom2_ids, atom2_starts, out_feat=None):

    n_atom, n_nu, n_feat = env.shape
    (n_pairs,) = pair_first.shape
    (n_atoms_with_pairs,) = atom2_ids.shape

    if out_feat is None:
        out_feat = torch.zeros((n_atom, n_feat), dtype=env.dtype, device=env.device)

    dtype = tl.float32
    if env.dtype == torch.float64:
        dtype = tl.float64

    grid = lambda META: (n_atoms_with_pairs, triton.cdiv(n_feat, META["FEAT_BLOCK_SIZE"]))

    featsum_kernel[grid](
        out_feat,
        env.contiguous(),
        sense.contiguous(),
        pair_first.contiguous(),
        pair_second,
        atom2_ids,
        atom2_starts,
        n_atoms_with_pairs,
        n_nu,
        n_feat,
        ATOM_COUNT_BUCKET=n_atoms_with_pairs.bit_length() // 4,
        dtype=dtype,
    )
    return out_feat


def featsum(env, sense, pfirst, psecond):
    if env.device == torch.device("cpu"):
        return featsum_alternative(env, sense, pfirst, psecond)
    _, atom2_ids, atom2_starts, psecond, (sense, pfirst) = resort_pairs_cached(psecond, [sense, pfirst], env.shape[0])
    return featsum_triton(env, sense, pfirst, psecond, atom2_ids, atom2_starts, out_feat=None)


triton_kernels = MessagePassingKernels(
    "triton",
    envsum,
    sensesum,
    featsum,
)
