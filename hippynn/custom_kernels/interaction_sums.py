"""
Order of summation in the interaction layers of HIP-NN, HIP-NN-TS and HIP-HOP-NN.

In the interaction sum VSZ, V denotes the interaction weights, S the sensitivities
and Z the input features. Ordinarily we compute the environment E = SZ and then
multiply by V (postmix). Since we use the same weights for all neighbors and all
tensor components, we can also multiply V by Z first and then sum over neighbors
using S (premix). There is no nonlinearity between the two operations.

In either case pytorch autograd takes care of the backwards pass using the
kernels for the individual operations. See :doc:`/user_guide/ckernels`.
"""

import warnings
from statistics import median
from time import perf_counter

import torch

from .. import custom_kernels, settings
from .indexmul_operations import angsum, mixmsg
from .utils import _DEVICE_CONTEXT_LOCK, _triton_autotuners


def postmix(sense, features, weights, pair_first, pair_second, angular=None):
    """Computes the environment and then multiplies it by the interaction weights."""
    n_dist, nf_out, nf_in = weights.shape
    if angular is None:
        env = custom_kernels.envsum(sense, features, pair_first, pair_second)
    else:
        env = custom_kernels.tensor_envsum(angular, sense, features, pair_first, pair_second)
    # We would rather copy the weights than the environment, which is usually much larger.
    # We could avoid this copy too by changing the order of the indices when initializing the weights.
    flat_weights = weights.transpose(1, 2).reshape(n_dist * nf_in, nf_out)
    result = torch.mm(env.reshape(-1, n_dist * nf_in), flat_weights)
    if angular is not None:
        result = result.reshape(features.shape[0], angular.shape[1], nf_out)
    return result


def premix(sense, features, weights, pair_first, pair_second, angular=None):
    """Multiplies the atom features by the interaction weights before summing over neighbors."""
    n_dist, nf_out, nf_in = weights.shape
    premixed = torch.mm(features, weights.reshape(n_dist * nf_out, nf_in).t())
    premixed = premixed.reshape(features.shape[0], n_dist, nf_out)
    if angular is None:
        # featsum gathers from its first atom and accumulates onto its second.
        return custom_kernels.featsum(premixed, sense, pair_second, pair_first)
    # Autocast may change the dtype of the matrix product. The indexmul kernels need matching dtypes.
    if sense.dtype != premixed.dtype or angular.dtype != premixed.dtype:
        dtype = torch.promote_types(torch.promote_types(sense.dtype, angular.dtype), premixed.dtype)
        sense, angular, premixed = sense.to(dtype), angular.to(dtype), premixed.to(dtype)
    # Keep the sparse matrix multiply inside indexmul in the same dtype.
    with torch.autocast(features.device.type, enabled=False):
        messages = mixmsg(sense, premixed, pair_second)
        return angsum(angular, messages, pair_first, features.shape[0])


_schedule_cache = {}


@torch.no_grad()
def _time_schedules(args, device):
    """Choose the faster order, or the other order if one runs out of memory during timing."""
    timings = {premix: [], postmix: []}
    for run in range(4):
        for schedule, times in timings.items():
            start = perf_counter()
            try:
                schedule(*args)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elif device.type == "mps":
                    torch.mps.synchronize()
            except torch.OutOfMemoryError as error:
                # As of Dec 2026, triton 3.9 only releases arguments on success.
                # Free the failed launch's buffers before trying the other order.
                with _DEVICE_CONTEXT_LOCK:
                    for tuner in _triton_autotuners:
                        tuner.nargs = None
                other = postmix if schedule is premix else premix
                warnings.warn(
                    f"Ran out of memory timing {schedule.__name__}. Using {other.__name__} instead.\n{error}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return other
            if run > 0:  # Allow for compilation on the first call to each schedule.
                times.append(perf_counter() - start)
    return min(timings, key=lambda schedule: median(timings[schedule]))


def _pair_costs(weights, angular):
    """Estimate the number of multiply-adds for each pair in the premix and postmix sums over neighbors."""
    n_dist, nf_out, nf_in = weights.shape
    if angular is None:
        return nf_out * n_dist, n_dist * nf_in
    n_tensor = angular.shape[1]
    return nf_out * n_dist + n_tensor * nf_out, n_tensor * n_dist * nf_in


def _select_schedule(sense, features, weights, pair_first, pair_second, angular):
    """Choose the order of summation, timing both orders if necessary."""
    schedule = settings.INTERACTION_SCHEDULE
    if schedule == "postmix":
        return postmix
    if schedule == "premix":
        return premix
    if schedule not in ("heuristic", "auto"):
        raise ValueError(f"Unknown INTERACTION_SCHEDULE: {schedule!r}")

    if torch.compiler.is_compiling():
        # We can't time the two orders while tracing, and comparing costs that depend on the numbers
        # of atoms and pairs could compile the layer again for another batch. The sum over neighbors
        # takes most of the time, and its cost for each pair depends only on the shape of the layer.
        premix_cost, postmix_cost = _pair_costs(weights, angular)
        return premix if premix_cost < postmix_cost else postmix

    n_atoms, n_pairs = features.shape[0], sense.shape[0]
    if not n_pairs:
        return postmix
    n_dist, nf_out, nf_in = weights.shape
    n_tensor = 1 if angular is None else angular.shape[1]

    # Estimate the number of multiply-adds in the forward pass. For pair p, let
    # i = pair_first[p] and j = pair_second[p]. The indices k, f, a and d refer to the
    # radial sensitivities, input features, output features and tensor components, respectively.

    # Premix: Multiply the features Z by the weights V once for each atom.
    #   mm:     Q[j,k,a] = sum_f V[k,a,f] Z[j,f]
    #   mixmsg: M[p,a] = sum_k S[p,k] Q[j,k,a]
    #   angsum: Y[i,d,a] += T[p,d] M[p,a]
    # For scalar HIP-NN, featsum computes M and sums it directly onto atom i.
    premix_pair_cost, postmix_pair_cost = _pair_costs(weights, angular)
    premix_mm_cost = n_atoms * n_dist * nf_out * nf_in
    premix_cost = premix_mm_cost + n_pairs * premix_pair_cost

    # Postmix: Compute the environment E, then multiply by V for each tensor component.
    #   envsum or tensor_envsum: E[i,d,k,f] += (T[p,d] S[p,k]) Z[j,f]
    #   mm:                     Y[i,d,a] = sum_{k,f} V[k,a,f] E[i,d,k,f]
    # We neglect the cost of forming T*S. For scalar HIP-NN we can just take T = 1.
    postmix_mm_cost = n_atoms * n_tensor * nf_out * n_dist * nf_in
    postmix_cost = postmix_mm_cost + n_pairs * postmix_pair_cost

    if schedule == "heuristic":
        return premix if premix_cost < postmix_cost else postmix

    # This estimate doesn't account for memory access or for how much faster we can do
    # a matrix multiplication than a sum over neighbors. Unless the estimates differ by
    # more than a factor of ten, we time both ways of computing the interaction sum.
    if postmix_cost > 10 * premix_cost:
        return premix
    if premix_cost > 10 * postmix_cost:
        return postmix

    args = sense, features, weights, pair_first, pair_second, angular
    return _time_schedules(args, features.device)


def _schedule_key(sense, features, weights, angular):
    n_atoms, n_pairs = features.shape[0], sense.shape[0]
    if not n_pairs:
        return None

    # Group similar numbers of atoms and neighbors so we don't have to repeat the
    # timings every time the number of atoms or pairs in a batch changes slightly.
    degree = (n_pairs + n_atoms - 1) // n_atoms
    return (
        features.device,
        features.dtype,
        weights.shape,
        None if angular is None else angular.shape[1],
        (n_atoms - 1).bit_length(),
        (degree - 1).bit_length(),
    )


def interaction_sum(sense, features, weights, pair_first, pair_second, angular=None):
    """
    Computes the contribution of the neighbors to the interaction layer, i.e.
    the interaction sum without the self-interaction or bias.

    For each pair p with first atom i and second atom j we have::

        output[i,d,a] += sum_{k,f} angular[p,d] * sense[p,k] * weights[k,a,f] * features[j,f]

    For scalar HIP-NN we omit the angular factor and the index d. The order of
    summation is determined by ``INTERACTION_SCHEDULE``. See :doc:`/user_guide/ckernels`.

    :param sense: (n_pairs, n_dist) floating point tensor of radial sensitivities
    :param features: (n_atoms, nf_in) floating point tensor of input features
    :param weights: (n_dist, nf_out, nf_in) floating point tensor of interaction weights
    :param pair_first: (n_pairs,) index tensor indicating first atom of pair
    :param pair_second: (n_pairs,) index tensor indicating second atom of pair
    :param angular: (n_pairs, n_tensor) floating point tensor, or None for scalar HIP-NN
    :return: features (n_atoms, nf_out) if angular is None, otherwise (n_atoms, n_tensor, nf_out)
    """
    args = sense, features, weights, pair_first, pair_second, angular
    # Computing the cache key makes torch.compile specialize on the numbers of
    # atoms and pairs, although the order it uses is independent of the batch size.
    if torch.compiler.is_compiling():
        schedule = _select_schedule(*args)
        return schedule(*args)

    key = _schedule_key(sense, features, weights, angular)
    schedule = _schedule_cache.get(key)
    if schedule is None:
        schedule = _select_schedule(*args)
        _schedule_cache[key] = schedule
    return schedule(*args)
