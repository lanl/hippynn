"""
Environment and premix operations as views of the active indexed bilinear contraction.

For pair p, i = pair_first[p] is the central atom and j = pair_second[p] is its neighbor.
The environment kernels call the sensitivity and feature counts n_nu and n_feat.
In the interaction layer, n_dist counts radial sensitivities, nf_in and nf_out count
input and output features, and n_tensor counts angular components.

Singleton axes are added and removed with unsqueeze/squeeze, not indexing.
Indexing such as x[:, :, None] or y[..., 0] records Slice/Select backward nodes,
each of which allocates a zero tensor of the full input shape and copies into it.
That cost recurs when the backward passes are themselves differentiated for force training.
"""

from .. import custom_kernels
from .registry import MessagePassingKernels


def envsum(sensitivities, features, pair_first, pair_second):
    """Build the environment (n_atoms, n_nu, n_feat) by summing outer products over neighbors.

    Given sensitivities (n_pairs, n_nu) and features (n_atoms, n_feat), each pair contributes
    sensitivities[p, k] * features[j, f] to env[i, k, f]. Atoms with no neighbors have a zero environment.
    """
    result = custom_kernels.indexmul(
        sensitivities.unsqueeze(2).unsqueeze(3),
        features.unsqueeze(2).unsqueeze(3),
        alpha=None,
        beta=pair_second,
        gamma=pair_first,
        output_size=features.shape[0],
    )
    return result.squeeze(3)


def sensesum(env, features, pair_first, pair_second):
    """Compute the sensitivity gradient (n_pairs, n_nu) in the original pair order.

    Given the environment gradient env (n_atoms, n_nu, n_feat) and features (n_atoms, n_feat),
    sum env[i, k, f] * features[j, f] over f for each pair p and sensitivity channel k.
    """
    result = custom_kernels.indexmul(env.unsqueeze(2), features.unsqueeze(1).unsqueeze(2), pair_first, pair_second)
    return result.squeeze(3).squeeze(2)


def featsum(env, sense, pair_first, pair_second):
    """Compute the feature gradient (n_atoms, n_feat) by reversing the direction of mixmsg.

    Given the environment gradient env (n_atoms, n_nu, n_feat) and sense (n_pairs, n_nu),
    sum sense[p, k] * env[i, k, f] over k. Gather from atom i and accumulate onto atom j.
    """
    return mixmsg(sense, env, pair_first, pair_second)


def mixmsg(sense, premixed, pair_second, pair_first=None):
    """Form radial messages by contracting pair sensitivities with premixed atom features.

    Given sense (n_pairs, n_dist) and premixed (n_atoms, n_dist, nf_out), sum
    sense[p, k] * premixed[j, k, a] over k. Without pair_first, return messages
    (n_pairs, nf_out) for angsum. Otherwise sum onto atoms i and return (n_atoms, nf_out).
    """
    n_atoms = None if pair_first is None else premixed.shape[0]
    result = custom_kernels.indexmul(
        sense.unsqueeze(1).unsqueeze(2), premixed.transpose(1, 2).unsqueeze(2), None, pair_second, pair_first, n_atoms
    )
    return result.squeeze(3).squeeze(1)


def angsum(angular, messages, pair_first, n_atoms):
    """Accumulate angularly weighted messages into tensor features (n_atoms, n_tensor, nf_out).

    Both angular (n_pairs, n_tensor) and messages (n_pairs, nf_out) are in pair order.
    Each pair contributes angular[p, d] * messages[p, a] to output[i, d, a].
    Pass the full atom count as n_atoms to include isolated atoms.
    """
    result = custom_kernels.indexmul(
        angular.unsqueeze(2).unsqueeze(3),
        messages.unsqueeze(2).unsqueeze(3),
        alpha=None,
        beta=None,
        gamma=pair_first,
        output_size=n_atoms,
    )
    return result.squeeze(3)


indexmul_env_kernels = MessagePassingKernels("indexmul", envsum, sensesum, featsum, wrap=False)
