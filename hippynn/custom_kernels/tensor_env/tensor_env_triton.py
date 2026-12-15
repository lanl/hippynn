"""
triton implementation of tensor_envsum for GPU.

Rather than storing the outer product of the tensor components and sensitivities
for each pair, we compute it as needed in the sum over neighbors.

Let ij denote a pair of atoms i and j, t a tensor component, nu a sensitivity
index and b a feature index. For tensor_envsum we multiply the pair tensors T,
the sensitivities s and the features z to obtain the environment E. For the
backwards pass we need three similar sums, one for each input. We can compute
all four with the same kernel::

    0: Tsz[i,t,nu,b] = sum_j        T[ij,t] s[ij,nu] z[j,b]
    1: Esz[ij,t]     = sum_{nu,b}   E[i,t,nu,b] s[ij,nu] z[j,b]
    2: ETz[ij,nu]    = sum_{t,b}    E[i,t,nu,b] T[ij,t] z[j,b]
    3: ETs[j,b]      = sum_{i,t,nu} E[i,t,nu,b] T[ij,t] s[ij,nu]

In the backwards pass for tensor_envsum, E in the last three expressions is
the gradient of the loss with respect to the environment. As for envsum, these
operations form a closed system under automatic differentiation.
"""

from itertools import product

import torch
from torch import Tensor
import triton
import triton.language as tl
from ..env.env_triton import env_short_list
from ..utils import BLOCK_SIZES, _lock_device, register_autotuner, resort_pairs, resort_pairs_cached, tuning_parameters
from ..registry import TensorMessagePassingKernels
from .tensor_env_pytorch import tensor_envsum as tensor_envsum_alternative


def _tensor_configs():
    return [
        triton.Config(dict(TENSOR_BLOCK_SIZE=t, SENS_BLOCK_SIZE=s, FEAT_BLOCK_SIZE=f), num_warps=w, num_stages=stages)
        for t, s, f, w, stages in product((1, 2, 4, 8, 16), (1, 2, 4, 8, 16, 32), BLOCK_SIZES, (1, 2, 4, 8), range(2, 7))
        if t * s * f <= 256 * 64 * w
    ]


def _fast_tiles(tensor, feat, reduce_feat, compute_ets, fused):
    """Preferred (sensitivity block, feature block, warps) for each set of outputs."""
    forward = not (reduce_feat or compute_ets)
    if feat <= 16:
        # Few features: work on more sensitivities per program.
        s = 32 if tensor <= 4 else 8
        return [(s, 16, 2), (s, 16, 1)] if forward else [(s, 16, 1), (s, 16, 2)]
    if tensor <= 4:
        # With few tensor components we can often span the sensitivities
        # and features in one tile, avoiding atomic adds in the backwards pass.
        wide = (32, 128, 2 if tensor == 1 else 4)
        narrow = (32, 64, 1 if tensor == 1 else 2)
        tiles = [wide, narrow] if reduce_feat else [narrow, wide]
        if forward:
            tiles.insert(0, (8, 128, 1) if tensor == 1 else (4, 64, 2))
        if tensor > 1:
            tiles.extend([(32, 128, 2), (4, 128, 1)])
        return tiles
    if fused and compute_ets:
        # Reduce over both tensor and sensitivity indices while accumulating
        # a new environment in the double backwards pass.
        return [(4, 64, 2), (4, 128, 4)]
    if feat > 128:
        return [(4, 128, 2), (4, 64, 2), (4, 256, 4), (4, 64, 1)]
    return [(4, 128, 2), (4, 64, 2), (8 if forward else 4, 128, 4)]


def _prune_tensor_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    level, warp_size, small_grid = tuning_parameters(args["atom_ids_ptr"])
    tensor = min(16, triton.next_power_of_2(args["tensor_size"]))
    sens = triton.next_power_of_2(args["sens_size"])
    feat = triton.next_power_of_2(args["feat_size"])
    reduce_feat = args["compute_esz"] or args["compute_etz"]
    fused = args["compute_tsz"] and (reduce_feat or args["compute_ets"])
    # When computing Tsz together with one of the other sums, we have to
    # keep both the input environment and the corresponding block of Tsz.
    budget = warp_size * (128 if fused else 256) // tensor
    if args["dtype"] == tl.float64:
        budget //= 2
    tiles = _fast_tiles(tensor, feat, reduce_feat, args["compute_ets"], fused)
    fast = env_short_list(tiles, sens, feat, budget, level)
    choices = []
    for config in configs:
        if config.kwargs["TENSOR_BLOCK_SIZE"] != tensor or (level != "full" and config.num_stages != 2):
            continue
        s, f = config.kwargs["SENS_BLOCK_SIZE"], config.kwargs["FEAT_BLOCK_SIZE"]
        w = config.num_warps
        if not (min(4, sens) <= s <= sens and f <= feat and s * f <= budget * w):
            continue
        if (s, f, w) in fast:
            choices.append(config)
        elif level in ("off", "fast"):
            continue
        elif f < min(64, feat):
            # On small grids trade more parallelism for extra atomic adds.
            if (small_grid or level == "full") and s == min(4, sens) and f == 32 and w <= 2:
                choices.append(config)
        elif level == "full" or (s <= 8 and w in (2, 4)):
            choices.append(config)
        elif w == 1 and s <= 8 and s * f <= 512:
            choices.append(config)
        elif s >= 16 and f <= 128 and (w == 2 or (tensor <= 4 and w == 1)):
            choices.append(config)
    return choices


@register_autotuner
@triton.autotune(
    configs=_tensor_configs(),
    key=(
        "tensor_size",
        "sens_size",
        "feat_size",
        "compute_tsz",
        "compute_esz",
        "compute_etz",
        "compute_ets",
        "ATOM_COUNT_BUCKET",
    ),
    prune_configs_by={"early_config_prune": _prune_tensor_configs},
    cache_results=True,
    reset_to_zero=("out_tsz_ptr", "out_esz_ptr", "out_etz_ptr", "out_ets_ptr"),
)
@triton.jit(do_not_specialize=["ATOM_COUNT_BUCKET"])
def tensor_products_kernel(
    out_tsz_ptr,
    out_esz_ptr,
    out_etz_ptr,
    out_ets_ptr,
    env_ptr,
    tensor_ptr,
    sens_ptr,
    feat_ptr,
    psecond_ptr,
    atom_ids_ptr,
    atom_starts_ptr,
    atom_size,
    tensor_size: tl.constexpr,
    sens_size: tl.constexpr,
    feat_size: tl.constexpr,
    compute_tsz: tl.constexpr,
    compute_esz: tl.constexpr,
    compute_etz: tl.constexpr,
    compute_ets: tl.constexpr,
    ATOM_COUNT_BUCKET,
    TENSOR_BLOCK_SIZE: tl.constexpr,
    SENS_BLOCK_SIZE: tl.constexpr,
    FEAT_BLOCK_SIZE: tl.constexpr,
    dtype: tl.constexpr = tl.float32,
):
    atom_id = tl.program_id(axis=0)
    # We only have three grid axes in triton, so we use the second for both
    # the tensor and sensitivity indices.
    ts_id = tl.program_id(axis=1)
    feat_id = tl.program_id(axis=2)
    num_tensor_blocks: tl.constexpr = tl.cdiv(tensor_size, TENSOR_BLOCK_SIZE)
    tensor_id = ts_id % num_tensor_blocks
    sens_id = ts_id // num_tensor_blocks

    valid_atom_id = atom_id < atom_size

    start = tl.load(atom_starts_ptr + atom_id, mask=valid_atom_id, other=0)
    end = tl.load(atom_starts_ptr + atom_id + 1, mask=valid_atom_id, other=0)
    target_id = tl.load(atom_ids_ptr + atom_id, mask=valid_atom_id, other=0).to(tl.int64)

    tensor_block_ids = tl.arange(0, TENSOR_BLOCK_SIZE) + (tensor_id * TENSOR_BLOCK_SIZE)
    sens_block_ids = tl.arange(0, SENS_BLOCK_SIZE) + (sens_id * SENS_BLOCK_SIZE)
    feat_block_ids = tl.arange(0, FEAT_BLOCK_SIZE) + (feat_id * FEAT_BLOCK_SIZE)

    valid_tensor = tensor_block_ids < tensor_size
    valid_sens = sens_block_ids < sens_size
    valid_feat = feat_block_ids < feat_size

    env_block_ids = (
        target_id * tensor_size * sens_size * feat_size
        + tensor_block_ids[:, None, None] * sens_size * feat_size
        + sens_block_ids[None, :, None] * feat_size
        + feat_block_ids[None, None, :]
    )
    valid_env = valid_tensor[:, None, None] & valid_sens[None, :, None] & valid_feat[None, None, :]

    # If an index we sum over is split between blocks, several programs can
    # contribute to the same result and we have to use atomic adds.
    single_tensor_block: tl.constexpr = TENSOR_BLOCK_SIZE >= tensor_size
    single_sens_block: tl.constexpr = SENS_BLOCK_SIZE >= sens_size
    single_feat_block: tl.constexpr = FEAT_BLOCK_SIZE >= feat_size

    if compute_esz or compute_etz or compute_ets:
        env = tl.load(env_ptr + env_block_ids, mask=valid_env, other=0.0)
    if compute_tsz:
        tsz = tl.zeros((TENSOR_BLOCK_SIZE, SENS_BLOCK_SIZE, FEAT_BLOCK_SIZE), dtype=dtype)

    for ind in range(start, end):
        atom2_id = tl.load(psecond_ptr + ind).to(tl.int64)
        if compute_tsz or compute_esz or compute_etz:
            feat = tl.load(feat_ptr + atom2_id * feat_size + feat_block_ids, mask=valid_feat, other=0.0)
        if compute_tsz or compute_etz or compute_ets:
            tensor = tl.load(tensor_ptr + ind * tensor_size + tensor_block_ids, mask=valid_tensor, other=0.0)
        if compute_tsz or compute_esz or compute_ets:
            sens = tl.load(sens_ptr + ind * sens_size + sens_block_ids, mask=valid_sens, other=0.0)
        if compute_esz or compute_etz:
            env_feat = tl.sum(env * feat[None, None, :], axis=2)
        if compute_tsz or compute_ets:
            tensor_sens = tensor[:, None, None] * sens[None, :, None]

        if compute_tsz:
            tsz += tensor_sens * feat[None, None, :]
        if compute_esz:
            esz = tl.sum(env_feat * sens[None, :], axis=1)
            if single_sens_block and single_feat_block:
                tl.store(out_esz_ptr + ind * tensor_size + tensor_block_ids, esz, mask=valid_tensor)
            else:
                tl.atomic_add(out_esz_ptr + ind * tensor_size + tensor_block_ids, esz, mask=valid_tensor)
        if compute_etz:
            etz = tl.sum(env_feat * tensor[:, None], axis=0)
            if single_tensor_block and single_feat_block:
                tl.store(out_etz_ptr + ind * sens_size + sens_block_ids, etz, mask=valid_sens)
            else:
                tl.atomic_add(out_etz_ptr + ind * sens_size + sens_block_ids, etz, mask=valid_sens)
        if compute_ets:
            ets = tl.sum(tl.reshape(env * tensor_sens, (TENSOR_BLOCK_SIZE * SENS_BLOCK_SIZE, FEAT_BLOCK_SIZE)), axis=0)
            if single_tensor_block and single_sens_block:
                tl.store(out_ets_ptr + ind * feat_size + feat_block_ids, ets, mask=valid_feat)
            else:
                tl.atomic_add(out_ets_ptr + ind * feat_size + feat_block_ids, ets, mask=valid_feat)

    if compute_tsz:
        tl.store(out_tsz_ptr + env_block_ids, tsz, mask=valid_env)


def _product_shapes(env, tensors, sense, features, pair_second):
    if env is None:
        n_atom, n_feat = features.shape
        n_tensor, n_nu = tensors.shape[1], sense.shape[1]
    else:
        n_atom, n_tensor, n_nu, n_feat = env.shape
    (n_pairs,) = pair_second.shape
    return (n_atom, n_tensor, n_nu, n_feat), (n_pairs, n_tensor), (n_pairs, n_nu), (n_atom, n_feat)


@torch.library.custom_op("hippynn::tensor_products_triton", mutates_args=(), device_types="cuda")
def tensor_products(
    env: Tensor | None,
    tensors: Tensor | None,
    sense: Tensor | None,
    features: Tensor | None,
    compute: list[bool],
    pair_second: Tensor,
    atom_ids: Tensor,
    atom_starts: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Compute the sums indicated by ``compute``, in the order given above.

    The pairs must be sorted by first atom, with atom_ids and atom_starts as
    returned by :func:`~hippynn.custom_kernels.utils.resort_pairs_cached`.
    We pass None for unused inputs and return empty tensors for unused outputs.
    """
    env, tensors, sense, features = (None if op is None else op.contiguous() for op in (env, tensors, sense, features))
    ref = features if env is None else env
    shapes = _product_shapes(env, tensors, sense, features, pair_second)
    n_atom, n_tensor, n_nu, n_feat = shapes[0]
    (n_atom_with_pairs,) = atom_ids.shape
    # The kernel returns one ETs per pair, not per atom, until the index_add_ below.
    kernel_shapes = (*shapes[:3], (pair_second.shape[0], n_feat))
    outputs = [ref.new_zeros(shape if c else (0,)) for c, shape in zip(compute, kernel_shapes, strict=True)]

    dtype = tl.float32
    if ref.dtype == torch.float64:
        dtype = tl.float64

    grid = lambda META: (
        n_atom_with_pairs,
        triton.cdiv(n_tensor, META["TENSOR_BLOCK_SIZE"]) * triton.cdiv(n_nu, META["SENS_BLOCK_SIZE"]),
        triton.cdiv(n_feat, META["FEAT_BLOCK_SIZE"]),
    )
    with _lock_device(ref):
        tensor_products_kernel[grid](
            *outputs,
            env,
            tensors,
            sense,
            features,
            pair_second,
            atom_ids,
            atom_starts,
            n_atom_with_pairs,
            n_tensor,
            n_nu,
            n_feat,
            *compute,
            ATOM_COUNT_BUCKET=n_atom_with_pairs.bit_length() // 4,
            dtype=dtype,
        )

    # For ETs the kernel sums over t and nu for each pair. We still have
    # to accumulate onto the second atom of the pair, as in featsum.
    if compute[3]:
        outputs[3] = ref.new_zeros((n_atom, n_feat)).index_add_(0, pair_second, outputs[3])
    return tuple(outputs)


@tensor_products.register_fake
def _empty_products(env, tensors, sense, features, compute, pair_second, atom_ids, atom_starts):
    ref = features if env is None else env
    shapes = _product_shapes(env, tensors, sense, features, pair_second)
    return tuple(ref.new_empty(shape if c else (0,)) for c, shape in zip(compute, shapes, strict=True))


def _setup_context(ctx, inputs, output):
    env, tensors, sense, features, compute, pair_second, atom_ids, atom_starts = inputs
    # Save the original inputs for double backward, not the contiguous copies used by the kernel.
    ctx.save_for_backward(env, tensors, sense, features, pair_second, atom_ids, atom_starts)
    ctx.compute = compute
    ctx.set_materialize_grads(False)


def _backward(ctx, *grad_outputs):
    *operands, pair_second, atom_ids, atom_starts = ctx.saved_tensors
    needs_grad = ctx.needs_input_grad[:4]

    # Notice that output k is the product of the three inputs other than input k,
    # summed over the appropriate indices. If g is the gradient of the loss with
    # respect to output k, we put g in place of input k and compute the other
    # three sums. For example, for the backwards pass of Tsz we put g in place of E.
    # If we computed several outputs, we add up the contributions from each:
    #   k=0, g = d/dTsz[i,t,nu,b]: dT[ij,t]     = sum_{nu,b}   g[i,t,nu,b] s[ij,nu] z[j,b]     (Esz with E = g)
    #                              ds[ij,nu]    = sum_{t,b}    g[i,t,nu,b] T[ij,t] z[j,b]      (ETz with E = g)
    #                              dz[j,b]      = sum_{i,t,nu} g[i,t,nu,b] T[ij,t] s[ij,nu]    (ETs with E = g)
    #   k=1, g = d/dEsz[ij,t]:     dE[i,t,nu,b] = sum_j        g[ij,t] s[ij,nu] z[j,b]         (Tsz with T = g)
    #                              ds[ij,nu]    = sum_{t,b}    E[i,t,nu,b] g[ij,t] z[j,b]      (ETz with T = g)
    #                              dz[j,b]      = sum_{i,t,nu} E[i,t,nu,b] g[ij,t] s[ij,nu]    (ETs with T = g)
    #   k=2, g = d/dETz[ij,nu]:    dE[i,t,nu,b] = sum_j        T[ij,t] g[ij,nu] z[j,b]         (Tsz with s = g)
    #                              dT[ij,t]     = sum_{nu,b}   E[i,t,nu,b] g[ij,nu] z[j,b]     (Esz with s = g)
    #                              dz[j,b]      = sum_{i,t,nu} E[i,t,nu,b] T[ij,t] g[ij,nu]    (ETs with s = g)
    #   k=3, g = d/dETs[j,b]:      dE[i,t,nu,b] = sum_j        T[ij,t] s[ij,nu] g[j,b]         (Tsz with z = g)
    #                              dT[ij,t]     = sum_{nu,b}   E[i,t,nu,b] s[ij,nu] g[j,b]     (Esz with z = g)
    #                              ds[ij,nu]    = sum_{t,b}    E[i,t,nu,b] T[ij,t] g[j,b]      (ETz with z = g)
    # Thus for tensor_envsum (Tsz only) we need just one call for the backwards
    # pass and up to three for the double-backwards pass (Esz, ETz and ETs).
    grads = [None] * 4
    for k, (computed, grad) in enumerate(zip(ctx.compute, grad_outputs, strict=True)):
        compute = [m != k and needs_grad[m] for m in range(4)]
        if not computed or grad is None or not any(compute):
            continue
        args = list(operands)
        args[k] = grad
        outputs = tensor_products(*args, compute, pair_second, atom_ids, atom_starts)
        for m, out in enumerate(outputs):
            if compute[m]:
                grads[m] = out if grads[m] is None else grads[m] + out

    return (*grads, None, None, None, None)


tensor_products.register_autograd(_backward, setup_context=_setup_context)


def tensor_envsum(tensors, sense, features, pair_first, pair_second):
    if features.device.type == "cpu" or pair_first.shape[0] == 0:
        return tensor_envsum_alternative(tensors, sense, features, pair_first, pair_second)
    # The permutation is part of the autograd graph. When compiling, trace the
    # sort itself rather than looking up tensor identities in the Python cache.
    sort = resort_pairs if torch.compiler.is_compiling() else resort_pairs_cached
    _, atom_ids, atom_starts, _, (tensors, sense, pair_second) = sort(pair_first, [tensors, sense, pair_second], features.shape[0])
    compute = [True, False, False, False]
    env = tensor_products(None, tensors, sense, features, compute, pair_second, atom_ids, atom_starts)[0]
    n_atom, n_tensor, n_nu, n_feat = env.shape
    return env.reshape(n_atom, n_tensor * n_nu, n_feat)


triton_tensor_kernels = TensorMessagePassingKernels("triton", tensor_envsum)
