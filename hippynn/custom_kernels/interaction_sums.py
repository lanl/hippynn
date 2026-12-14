"""
Order of summation in the interaction layers of scalar HIP-NN and HIP-HOP-NN.

In the interaction sum VSZ, V denotes the interaction weights, S the sensitivities
and Z the input features. Ordinarily we compute the environment E = SZ and then
multiply by V (postmix). Since we use the same weights for all neighbors and all
tensor components, we can also multiply V by Z first and then sum over neighbors
using S (premix). There is no nonlinearity between the two operations.

In either case pytorch autograd takes care of the backwards pass using the
kernels for the individual operations. See :doc:`/user_guide/ckernels`.
"""

import traceback
import warnings
from statistics import median
from time import perf_counter

import torch

from .. import custom_kernels, settings
from .indexmul_operations import angsum, mixmsg


def tensor_envsum(tensors, sense, features, pair_first, pair_second):
    """
    Sum the outer product of the tensor components, sensitivities and features
    over neighbors. The result has shape (n_atoms, n_tensor * n_sensitivities, n_features).

    ``USE_TENSOR_ENV_KERNELS`` selects the implementation. By default we use indexmul.
    """
    return custom_kernels._tensor_envsum(tensors, sense, features, pair_first, pair_second)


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
        # No need to store a message for every pair and multiply it by 1 in angsum.
        return mixmsg(sense, premixed, pair_second, pair_first)
    messages = mixmsg(sense, premixed, pair_second)
    return angsum(angular, messages, pair_first, features.shape[0])


_schedule_cache = {}


def clear_schedule_cache():
    """Forget the choices made by automatic scheduling so we can time the interaction sums again."""
    _schedule_cache.clear()


@torch.no_grad()
def _time_schedules(args, device):
    """Return the faster schedule, or the schedule that failed and its exception."""
    timings = {premix: [], postmix: []}
    for run in range(4):
        for schedule, times in timings.items():
            start = perf_counter()
            try:
                schedule(*args)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
            except Exception as error:
                # There is no need to finish timing. Try the other schedule with autograd as usual.
                return schedule, error
            if run > 0:  # Allow for compilation on the first call to each schedule.
                times.append(perf_counter() - start)
    return min(timings, key=lambda schedule: median(timings[schedule])), None


def _select_schedule(sense, features, weights, pair_first, pair_second, angular):
    """Choose the order of summation, or return None if we need timings to decide."""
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

    # Estimate the number of multiply-adds in the forward pass. For pair p, let
    # i = pair_first[p] and j = pair_second[p]. The indices k, f, a and d refer to the
    # radial sensitivities, input features, output features and tensor components, respectively.

    # Premix: Multiply the features Z by the weights V once for each atom.
    #   mm:     Q[j,k,a] = sum_f V[k,a,f] Z[j,f]
    #   mixmsg: M[p,a] = sum_k S[p,k] Q[j,k,a]
    #   angsum: Y[i,d,a] += T[p,d] M[p,a]
    # For scalar HIP-NN we sum directly onto atom i in mixmsg, so there is no angsum.
    premix_mm_cost = n_atoms * n_dist * nf_out * nf_in
    mixmsg_cost = n_pairs * nf_out * n_dist
    angsum_cost = 0 if angular is None else n_pairs * n_tensor * nf_out
    premix_cost = premix_mm_cost + mixmsg_cost + angsum_cost

    # Postmix: Compute the environment E, then multiply by V for each tensor component.
    #   envsum or tensor_envsum: E[i,d,k,f] += (T[p,d] S[p,k]) Z[j,f]
    #   mm:                     Y[i,d,a] = sum_{k,f} V[k,a,f] E[i,d,k,f]
    # We neglect the cost of forming T*S. For scalar HIP-NN we can just take T = 1.
    envsum_cost = n_pairs * n_tensor * n_dist * nf_in
    postmix_mm_cost = n_atoms * n_tensor * nf_out * n_dist * nf_in
    postmix_cost = envsum_cost + postmix_mm_cost

    if schedule == "heuristic":
        return premix if premix_cost < postmix_cost else postmix

    # This estimate doesn't account for memory access or for how much faster we can do
    # a matrix multiplication than a sum over neighbors. Unless the estimates differ by
    # more than a factor of ten, we time both ways of computing the interaction sum.
    if postmix_cost > 10 * premix_cost:
        return premix
    if premix_cost > 10 * postmix_cost:
        return postmix
    return None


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
    schedule = _select_schedule(*args)
    if settings.INTERACTION_SCHEDULE != "auto":
        return schedule(*args)

    key = None
    failure = None
    if schedule is None:
        # Group similar numbers of atoms and neighbors so we don't have to repeat the
        # timings every time the number of atoms or pairs in a batch changes slightly.
        n_atoms, n_pairs = features.shape[0], sense.shape[0]
        degree = (n_pairs + n_atoms - 1) // n_atoms
        key = (
            features.device,
            features.dtype,
            weights.shape,
            angular is None,
            1 if angular is None else angular.shape[1],
            (n_atoms - 1).bit_length(),
            (degree - 1).bit_length(),
            settings.TRITON_AUTOTUNE,
            custom_kernels.indexmul,
            custom_kernels.envsum,
            custom_kernels._tensor_envsum,
        )
        schedule = _schedule_cache.get(key)
        if schedule is None:
            schedule, failure = _time_schedules(args, features.device)

    if failure is None:
        # A schedule which worked during timing may run out of memory on a later batch
        # or when we need to save tensors for the backwards pass.
        try:
            result = schedule(*args)
        except Exception as error:
            failure = error

    if failure is not None:
        # Keep the traceback but release any intermediate tensors before trying the other sum.
        traceback.clear_frames(failure.__traceback__)
        alternative = postmix if schedule is premix else premix
        try:
            result = alternative(*args)
        except Exception as error:
            failure.add_note(f"Interaction schedule: {schedule.__name__}")
            error.add_note(f"Interaction schedule: {alternative.__name__}")
            raise ExceptionGroup("Both automatic interaction schedules failed", [failure, error]) from None
        warnings.warn(
            f"Automatic interaction scheduling: {schedule.__name__} failed. Using {alternative.__name__} instead.\n"
            f"error message: {type(failure).__name__}: {failure}",
            RuntimeWarning,
            stacklevel=2,
        )
        schedule = alternative

    if key is not None:
        _schedule_cache[key] = schedule
    return result
