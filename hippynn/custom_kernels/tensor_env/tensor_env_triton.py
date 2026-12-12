"""
triton implementation of tensor_envsum, which fuses the outer product of pair tensors and sensitivities into envsum.

The kernel evaluates products of four operands: env E[i,t,nu,b], pair tensors T[ij,t], sensitivities s[ij,nu],
and features z[j,b], where ij is a pair of atoms i and j, t indexes tensor components, nu sensitivities, and b features.
Output k is the product of all operands except operand k, contracted down to the shape of operand k:

- 0: Tsz[i,t,nu,b] = sum_j T[ij,t] s[ij,nu] z[j,b]. This is tensor_envsum.
- 1: Esz[ij,t] = sum_{nu,b} E[i,t,nu,b] s[ij,nu] z[j,b]
- 2: ETz[ij,nu] = sum_{t,b} E[i,t,nu,b] T[ij,t] z[j,b]
- 3: ETs[j,b] = sum_{i,t,nu} E[i,t,nu,b] T[ij,t] s[ij,nu]

Because of this structure the gradient of every output is again a set of outputs of the same kernel,
so the operation is differentiable to any order.
"""
import torch
import triton
import triton.language as tl
from ..utils import _lock_device, resort_pairs_cached
from ..registry import TensorMessagePassingKernels
from .tensor_env_pytorch import tensor_envsum as tensor_envsum_alternative


def config_pruner(configs, nargs, **kwargs):
    """
    Trims the unnecessary config options based on the tensor, sens. and feat. sizes.

    Returns a list rather than a generator: newer triton versions call ``len()`` on the pruned configs.
    """
    p2_sizes = [triton.next_power_of_2(nargs[k]) for k in ("tensor_size", "sens_size", "feat_size")]
    block_names = ("TENSOR_BLOCK_SIZE", "SENS_BLOCK_SIZE", "FEAT_BLOCK_SIZE")

    used = set()
    pruned = []
    for config in configs:
        block_sizes = tuple(min(p2, config.kwargs[k]) for p2, k in zip(p2_sizes, block_names, strict=True))
        if (block_sizes, config.num_stages, config.num_warps) in used:
            continue
        used.add((block_sizes, config.num_stages, config.num_warps))
        pruned.append(
            triton.Config(dict(zip(block_names, block_sizes, strict=True)), num_stages=config.num_stages, num_warps=config.num_warps)
        )
    return pruned


def get_autotune_config():
    return [
        triton.Config({"TENSOR_BLOCK_SIZE": 16, "SENS_BLOCK_SIZE": s, "FEAT_BLOCK_SIZE": f}, num_warps=w, num_stages=n)
        for f in (64, 128, 256)
        for s in (4, 8)
        for w in (2, 4, 8)
        for n in (2, 3, 4, 5, 6)
    ]


@triton.autotune(
    configs=get_autotune_config(),
    key=["tensor_size", "sens_size", "feat_size", "compute_tsz", "compute_esz", "compute_etz", "compute_ets"],
    prune_configs_by={"early_config_prune": config_pruner},
    reset_to_zero=["out_tsz_ptr", "out_esz_ptr", "out_etz_ptr", "out_ets_ptr"],
)
@triton.jit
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
    TENSOR_BLOCK_SIZE: tl.constexpr,
    SENS_BLOCK_SIZE: tl.constexpr,
    FEAT_BLOCK_SIZE: tl.constexpr,
    dtype: tl.constexpr = tl.float32,
):
    atom_id = tl.program_id(axis=0)
    # Triton grids have only three axes, so tensor and sensitivity blocks share the second one.
    ts_id = tl.program_id(axis=1)
    feat_id = tl.program_id(axis=2)
    num_tensor_blocks: tl.constexpr = tl.cdiv(tensor_size, TENSOR_BLOCK_SIZE)
    tensor_id = ts_id % num_tensor_blocks
    sens_id = ts_id // num_tensor_blocks

    valid_atom_id = atom_id < atom_size

    start = tl.load(atom_starts_ptr + atom_id, mask=valid_atom_id, other=0)
    end = tl.load(atom_starts_ptr + atom_id + 1, mask=valid_atom_id, other=0)
    target_id = tl.load(atom_ids_ptr + atom_id, mask=valid_atom_id, other=0)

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

    # Sums over a block-split axis must be accumulated atomically across programs.
    single_tensor_block: tl.constexpr = TENSOR_BLOCK_SIZE >= tensor_size
    single_sens_block: tl.constexpr = SENS_BLOCK_SIZE >= sens_size
    single_feat_block: tl.constexpr = FEAT_BLOCK_SIZE >= feat_size

    if compute_esz or compute_etz or compute_ets:
        env = tl.load(env_ptr + env_block_ids, mask=valid_env, other=0.0)
    if compute_tsz:
        tsz = tl.zeros((TENSOR_BLOCK_SIZE, SENS_BLOCK_SIZE, FEAT_BLOCK_SIZE), dtype=dtype)

    for ind in range(start, end):
        atom2_id = tl.load(psecond_ptr + ind)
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


class TensorProducts(torch.autograd.Function):
    """
    Computes the selected outputs of the tensor products kernel; see the module docstring.
    Pairs must be sorted by first atom, with atom_ids and atom_starts as given by `resort_pairs_cached`.
    Unused operands may be None, and outputs which are not computed are returned as None.
    """

    @staticmethod
    def forward(ctx, env, tensors, sense, features, compute, pair_second, atom_ids, atom_starts):
        # The kernel indexes operands as contiguous row-major arrays.
        env, tensors, sense, features = (None if op is None else op.contiguous() for op in (env, tensors, sense, features))
        ctx.save_for_backward(env, tensors, sense, features, pair_second, atom_ids, atom_starts)
        ctx.compute = compute
        ctx.set_materialize_grads(False)

        if env is None:
            n_atom, n_feat = features.shape
            n_tensor, n_nu = tensors.shape[1], sense.shape[1]
        else:
            n_atom, n_tensor, n_nu, n_feat = env.shape
        (n_pairs,) = pair_second.shape
        (n_atom_with_pairs,) = atom_ids.shape

        ref = features if env is None else env
        shapes = (n_atom, n_tensor, n_nu, n_feat), (n_pairs, n_tensor), (n_pairs, n_nu), (n_pairs, n_feat)
        outputs = [ref.new_zeros(shape if c else (0,)) for c, shape in zip(compute, shapes, strict=True)]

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
                dtype=dtype,
            )

        if compute[3]:
            outputs[3] = ref.new_zeros((n_atom, n_feat)).index_add_(0, pair_second, outputs[3])
        return tuple(out if c else None for c, out in zip(compute, outputs, strict=True))

    @staticmethod
    def backward(ctx, *grad_outputs):
        *operands, pair_second, atom_ids, atom_starts = ctx.saved_tensors
        needs_grad = ctx.needs_input_grad[:4]

        # Each output is linear in each operand, so for the gradient g of output k, the gradient of operand m != k
        # is output m evaluated with operand k replaced by g. Gradients of an operand are summed over k:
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
        # There is one call per output computed in the forward pass, and each call computes every needed operand gradient.
        # So the backward of tensor_envsum (only Tsz) is one call, and its double backward (Esz, ETz, ETs) is three.
        grads = [None] * 4
        for k, (computed, grad) in enumerate(zip(ctx.compute, grad_outputs, strict=True)):
            compute = tuple(m != k and needs_grad[m] for m in range(4))
            if not computed or grad is None or not any(compute):
                continue
            args = list(operands)
            args[k] = grad.contiguous()
            outputs = TensorProducts.apply(*args, compute, pair_second, atom_ids, atom_starts)
            for m, out in enumerate(outputs):
                if out is not None:
                    grads[m] = out if grads[m] is None else grads[m] + out

        return (*grads, None, None, None, None)


def tensor_envsum(tensors, sense, features, pair_first, pair_second):
    if features.device.type == "cpu" or pair_first.shape[0] == 0:
        return tensor_envsum_alternative(tensors, sense, features, pair_first, pair_second)
    _, atom_ids, atom_starts, _, (tensors, sense, pair_second) = resort_pairs_cached(pair_first, [tensors, sense, pair_second], features.shape[0])
    compute = (True, False, False, False)
    env = TensorProducts.apply(None, tensors, sense, features, compute, pair_second, atom_ids, atom_starts)[0]
    n_atom, n_tensor, n_nu, n_feat = env.shape
    return env.reshape(n_atom, n_tensor * n_nu, n_feat)


triton_tensor_kernels = TensorMessagePassingKernels("triton", tensor_envsum)
