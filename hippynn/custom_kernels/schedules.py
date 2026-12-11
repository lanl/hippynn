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
from .indexed_bilinear.operations import angsum, mixmsg


def postmix(sense, features, weights, pair_first, pair_second, angular=None):
    """Sum the environment first, then mix distance and feature channels with one matrix product."""
    n_dist, n_out, n_in = weights.shape
    if angular is None:
        env = custom_kernels.envsum(sense, features, pair_first, pair_second)
    else:
        env = custom_kernels.tensor_envsum(angular, sense, features, pair_first, pair_second)
    # The environment reshape is a view; only the smaller weights are permuted and copied.
    # The weight permutation can be eliminated by reshaping the initialization.
    flat_weights = weights.transpose(1, 2).reshape(n_dist * n_in, n_out)
    result = torch.mm(env.reshape(-1, n_dist * n_in), flat_weights)
    if angular is not None:
        result = result.reshape(features.shape[0], angular.shape[1], n_out)
    return result


def premix(sense, features, weights, pair_first, pair_second, angular=None):
    """Mix features once per atom, then form radial messages and sum their angular components."""
    n_dist, n_out, n_in = weights.shape
    premixed = torch.mm(features, weights.reshape(n_dist * n_out, n_in).t())
    premixed = premixed.reshape(features.shape[0], n_dist, n_out)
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
    n, p = features.shape[0], sense.shape[0]
    if not p:
        return postmix
    k, a, f = weights.shape
    d = 1 if angular is None else angular.shape[1]
    # Use multiply-add counts to avoid compiling and allocating a clearly inferior alternative.
    pre = n * f * k * a + p * k * a + (p * d * a if angular is not None else 0)
    post = p * d * k * f + n * d * k * f * a
    if post > 10 * pre:
        return premix
    if pre > 10 * post:
        return postmix

    # Bucket atom count and mean neighbor count so nearby batches reuse the choice.
    degree = (p + n - 1) // n
    key = (features.device, features.dtype, weights.shape, angular is None, d, (n - 1).bit_length(), (degree - 1).bit_length(),
           custom_kernels.indexmul, custom_kernels.envsum, custom_kernels.tensor_envsum)
    if key not in _schedule_cache:
        args = sense, features, weights, pair_first, pair_second, angular
        _schedule_cache[key] = _time_schedules(args, features.device)
    return _schedule_cache[key]


def interaction_sum(sense, features, weights, pair_first, pair_second, angular=None):
    """
    Compute the weighted interaction, omitting the self term and bias.

    With weights[k,a,f], sum angular[p,d] * sense[p,k] * weights[k,a,f] * features[pair_second[p],f]
    over k, f and the pairs p of each central atom. Returns [atoms, d, a], or [atoms, a] for scalar interactions.
    """
    args = sense, features, weights, pair_first, pair_second, angular
    schedule = settings.INTERACTION_SCHEDULE
    if schedule == "postmix":
        return postmix(*args)
    if schedule == "premix":
        return premix(*args)
    if schedule == "auto":
        return _select_schedule(*args)(*args)
    raise ValueError(f"Unknown INTERACTION_SCHEDULE: {schedule!r}")
