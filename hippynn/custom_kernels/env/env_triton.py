"""
triton implementation of envsum custom kernels for GPU.
"""

from itertools import product

import torch
import triton
import triton.language as tl
from ..utils import BLOCK_SIZES, register_autotuner, resort_pairs_cached, tuning_parameters
from ..registry import MessagePassingKernels

# If numba is available, this implementation will default to numba on CPU. If not, use vanilla pytorch.
try:
    from .env_numba import new_envsum as envsum_alternative, new_sensesum as sensesum_alternative, new_featsum as featsum_alternative
except ImportError:
    # Load backup implementation for CPU tensors.
    from .env_pytorch import envsum as envsum_alternative, sensesum as sensesum_alternative, featsum as featsum_alternative


# Include blocks down to one element for layers with very few features or
# sensitivities. The largest per-warp budget is for 64 lanes in single precision.
_env_configs = [
    triton.Config(dict(SENS_BLOCK_SIZE=s, FEAT_BLOCK_SIZE=f), num_warps=w, num_stages=2)
    for s, f, w in product(BLOCK_SIZES, BLOCK_SIZES, (1, 2, 4, 8))
    if s * f <= 128 * 64 * w
]


def env_short_list(tiles, sens, feat, budget, level):
    """Fit the preferred (sensitivity block, feature block, warps) to the layer.

    For "off" keep only the first tile that fits the per-warp budget. Triton
    compiles the kernel without benchmarking when we return a single choice.
    """
    choices = set()
    for s, f, w in tiles:
        s, f = min(s, sens), min(f, feat)
        if s * f <= budget * w:
            choices.add((s, f, w))
            if level == "off":
                break
    return choices


def _prune_env(configs, args, rows, tiles, small_tiles):
    level, warp_size, small_grid = tuning_parameters(rows)
    sens = triton.next_power_of_2(args["sens_size"])
    feat = triton.next_power_of_2(args["feat_size"])
    budget = (64 if args["dtype"] == tl.float64 else 128) * warp_size
    if level == "moderate" and small_grid:
        # Splitting a reduction axis doesn't increase the number of programs.
        tiles = tiles + small_tiles
    fast = env_short_list(tiles, sens, feat, budget, level)

    choices = []
    for config in configs:
        s, f = config.kwargs["SENS_BLOCK_SIZE"], config.kwargs["FEAT_BLOCK_SIZE"]
        w = config.num_warps
        if not (min(16, sens) <= s <= sens and min(16, feat) <= f <= feat and s * f <= budget * w):
            continue
        if level == "full" or (s, f, w) in fast:
            choices.append(config)
        elif level == "moderate" and s >= min(32, sens) and f >= min(32, feat):
            # Compare rectangular and square tiles. Try four warps only
            # when each lane has at least eight elements to work on.
            area = max(32, s) * max(32, f)
            if area <= 4096 and (w <= 2 or (w == 4 and s * f >= 32 * warp_size)):
                choices.append(config)
            elif warp_size > 32 and area == 8192 and w == 1:
                choices.append(config)
    return choices


# For the input layer we can work on many sensitivities at once.
_narrow_tiles = [(256, 16, 2), (256, 16, 1), (16, 16, 1)]


def _prune_envsum(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    # Outer product. Span the features for reuse, but prefer a square
    # tile for layers with many features.
    tiles = [(32, 128, 1), (32, 128, 2), (16, 128, 1), (64, 64, 2)]
    if args["feat_size"] <= 16:
        tiles = _narrow_tiles
    elif args["feat_size"] > 128:
        tiles.reverse()
    return _prune_env(configs, args, args["atom_ids_ptr"], tiles, [(16, 32, 1), (32, 16, 1)])


def _prune_sensesum(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    # Reduce over contiguous features. Short chunks allow us to work on
    # many sensitivities in parallel without large reductions.
    tiles = [(64, 16, 1), (128, 16, 1), (64, 32, 1), (32, 128, 1)]
    if args["feat_size"] <= 16:
        tiles = _narrow_tiles
    elif args["sens_size"] <= 32:
        tiles.reverse()
    return _prune_env(configs, args, args["out_sense_ptr"], tiles, [(16, 32, 1)])


def _prune_featsum(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    # Reduce over strided sensitivities. Use wider feature blocks so
    # neighboring threads can load adjacent elements.
    tiles = [(64, 32, 1), (32, 64, 1), (32, 128, 1)]
    if args["feat_size"] <= 16:
        tiles = [(16 if args["sens_size"] <= 32 else 256, 16, 1), *_narrow_tiles]
    elif args["sens_size"] <= 32:
        tiles.reverse()
    return _prune_env(configs, args, args["atom2_ids_ptr"], tiles, [(32, 16, 1)])


@register_autotuner
@triton.autotune(
    configs=_env_configs,
    key=("sens_size", "feat_size", "ATOM_COUNT_BUCKET"),
    prune_configs_by={"early_config_prune": _prune_envsum},
    cache_results=True,
)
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
    target_id = tl.load(atom_ids_ptr + atom_id, mask=valid_atom_id, other=0).to(tl.int64)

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
        atom2_id = tl.load(psecond_ptr + ind).to(tl.int64)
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


@register_autotuner
@triton.autotune(
    configs=_env_configs,
    key=("sens_size", "feat_size", "PAIR_COUNT_BUCKET"),
    prune_configs_by={"early_config_prune": _prune_sensesum},
    cache_results=True,
)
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
    pair_id = tl.program_id(axis=0).to(tl.int64)
    sense_id = tl.program_id(axis=1)
    num_feat_blocks: tl.constexpr = tl.cdiv(feat_size, FEAT_BLOCK_SIZE)
    valid_pair = pair_id < pair_size

    first = tl.load(pfirst_ptr + pair_id, mask=valid_pair, other=0).to(tl.int64)
    second = tl.load(psecond_ptr + pair_id, mask=valid_pair, other=0).to(tl.int64)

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


@register_autotuner
@triton.autotune(
    configs=_env_configs,
    key=("sens_size", "feat_size", "ATOM_COUNT_BUCKET"),
    prune_configs_by={"early_config_prune": _prune_featsum},
    cache_results=True,
)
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
    target_id = tl.load(atom2_ids_ptr + atom_id, mask=valid_atom, other=0).to(tl.int64)

    feat_block_ids = tl.arange(0, FEAT_BLOCK_SIZE) + (feat_id * FEAT_BLOCK_SIZE)

    valid_feat = feat_block_ids < feat_size

    tmp = tl.zeros((FEAT_BLOCK_SIZE,), dtype=dtype)

    for ind in range(start, end):
        sens_block_ids = tl.arange(0, SENS_BLOCK_SIZE)
        for sense_id in range(num_sense_blocks):
            valid_sens = sens_block_ids < sens_size
            # [SENS_BLOCK_SIZE,], coming from the pair sensitivity
            sense = tl.load(sens_ptr + (ind * sens_size) + sens_block_ids, mask=valid_sens, other=0.0)
            atom1_ind = tl.load(pfirst_ptr + ind).to(tl.int64)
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
