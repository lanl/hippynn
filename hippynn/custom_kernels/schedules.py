"""
Contraction order for scalar HIP-NN and HIP-HOP interactions, independent of kernel selection.

For the HIP-NN interaction term VSZ, V denotes the learned interaction weights, S the
sensitivities and Z the input features. In postmix we form the environment E = SZ and
compute VE. In premix we form Q = VZ and contract Q with S. The weights are shared
across pairs and angular components and there is no nonlinearity between these steps.

Both orders use ordinary pytorch operations and the active custom kernels. Autograd
differentiates the chosen composition, so no schedule-specific backward is needed.
"""

from statistics import median
from time import perf_counter

import torch

from .. import custom_kernels, settings
from .indexmul_operations import angsum, mixmsg


def postmix(sense, features, weights, pair_first, pair_second, angular=None):
    """Sum the environment first, then mix distance and feature channels with one matrix product."""
    n_dist, nf_out, nf_in = weights.shape
    if angular is None:
        env = custom_kernels.envsum(sense, features, pair_first, pair_second)
    else:
        env = custom_kernels.tensor_envsum(angular, sense, features, pair_first, pair_second)
    # The environment reshape is a view; only the smaller weights are permuted and copied.
    # The weight permutation can be eliminated by reshaping the initialization.
    flat_weights = weights.transpose(1, 2).reshape(n_dist * nf_in, nf_out)
    result = torch.mm(env.reshape(-1, n_dist * nf_in), flat_weights)
    if angular is not None:
        result = result.reshape(features.shape[0], angular.shape[1], nf_out)
    return result


def premix(sense, features, weights, pair_first, pair_second, angular=None):
    """Mix features once per atom, then form radial messages and sum their angular components."""
    n_dist, nf_out, nf_in = weights.shape
    premixed = torch.mm(features, weights.reshape(n_dist * nf_out, nf_in).t())
    premixed = premixed.reshape(features.shape[0], n_dist, nf_out)
    if angular is None:
        # Accumulate directly, without a message tensor or an angular column of ones.
        return mixmsg(sense, premixed, pair_second, pair_first)
    messages = mixmsg(sense, premixed, pair_second)
    return angsum(angular, messages, pair_first, features.shape[0])


_schedule_cache = {}


@torch.no_grad()
def _time_schedules(args, device):
    """Compare warm forwards only; neither trial becomes part of the autograd graph."""
    timings = {premix: [], postmix: []}
    for schedule in timings:
        schedule(*args)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    for _ in range(3):
        for schedule, times in timings.items():
            start = perf_counter()
            schedule(*args)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append(perf_counter() - start)
    return min(timings, key=lambda schedule: median(timings[schedule]))


def _select_schedule(sense, features, weights, pair_first, pair_second, angular):
    schedule = settings.INTERACTION_SCHEDULE
    if schedule == "postmix":
        return postmix
    if schedule == "premix":
        return premix
    if schedule not in ("heuristic", "auto"):
        raise ValueError(f"Unknown INTERACTION_SCHEDULE: {schedule!r}")

    n_atoms, n_pairs = features.shape[0], sense.shape[0]
    if not n_pairs:
        return postmix
    n_dist, nf_out, nf_in = weights.shape
    n_tensor = 1 if angular is None else angular.shape[1]

    # Count forward multiply-adds. For pair p, i is pair_first[p] and j is pair_second[p].
    # Premix: apply V to each atom's features Z once, before visiting its neighbors.
    #   mm:     Q[j,k,a] = sum_f V[k,a,f] Z[j,f]
    #   mixmsg: M[p,a] = sum_k S[p,k] Q[j,k,a]
    #   angsum: Y[i,d,a] += T[p,d] M[p,a]
    # For scalar interactions mixmsg sums directly onto i, so there is no separate angsum.
    premix_mm_cost = n_atoms * n_dist * nf_out * nf_in
    mixmsg_cost = n_pairs * nf_out * n_dist
    angsum_cost = 0 if angular is None else n_pairs * n_tensor * nf_out
    premix_cost = premix_mm_cost + mixmsg_cost + angsum_cost

    # Postmix: accumulate the environment E, then apply V separately for each tensor component.
    #   envsum or tensor_envsum: E[i,d,k,f] += (T[p,d] S[p,k]) Z[j,f]
    #   mm:                     Y[i,d,a] = sum_{k,f} V[k,a,f] E[i,d,k,f]
    # Count the accumulation, not the separate cost of forming T*S. For scalar envsum, T is just 1.
    envsum_cost = n_pairs * n_tensor * n_dist * nf_in
    postmix_mm_cost = n_atoms * n_tensor * nf_out * n_dist * nf_in
    postmix_cost = envsum_cost + postmix_mm_cost

    if schedule == "heuristic":
        return premix if premix_cost < postmix_cost else postmix

    # In auto mode, skip compiling and allocating the more expensive schedule only for a large cost difference.
    # Otherwise time both: the counts ignore memory traffic and the relative speeds of mm and indexed sums.
    if postmix_cost > 10 * premix_cost:
        return premix
    if premix_cost > 10 * postmix_cost:
        return postmix

    # Bucket atom count and mean neighbor count so nearby batches reuse the choice.
    degree = (n_pairs + n_atoms - 1) // n_atoms
    key = (
        features.device,
        features.dtype,
        weights.shape,
        angular is None,
        n_tensor,
        (n_atoms - 1).bit_length(),
        (degree - 1).bit_length(),
        custom_kernels.indexmul,
        custom_kernels.envsum,
        custom_kernels.tensor_envsum,
    )
    if key not in _schedule_cache:
        args = sense, features, weights, pair_first, pair_second, angular
        _schedule_cache[key] = _time_schedules(args, features.device)
    return _schedule_cache[key]


def interaction_sum(sense, features, weights, pair_first, pair_second, angular=None):
    """
    Compute the weighted interaction, omitting the self term and bias.

    Contract sense (n_pairs, n_dist), features (n_atoms, nf_in) and weights (n_dist, nf_out, nf_in)
    with optional angular components (n_pairs, n_tensor). For each central atom, sum
    angular[p,d] * sense[p,k] * weights[k,a,f] * features[pair_second[p],f] over k, f and its pairs p.
    Return (n_atoms, n_tensor, nf_out), or (n_atoms, nf_out) when the angular factor is omitted.
    """
    args = sense, features, weights, pair_first, pair_second, angular
    schedule = _select_schedule(*args)
    return schedule(*args)
