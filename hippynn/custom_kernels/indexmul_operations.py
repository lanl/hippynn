"""
Environment and premix operations as views of the active indexed bilinear contraction.

For pair p, i = pair_first[p] is the central atom and j = pair_second[p] is its neighbor.
N counts atoms, P pairs, K radial sensitivities, F input features, A output features and
D angular components.

Singleton axes are added and removed with unsqueeze/squeeze, not indexing.
Indexing such as x[:, :, None] or y[..., 0] records Slice/Select backward nodes,
each of which allocates a zero tensor of the full input shape and copies into it.
That cost recurs when the backward passes are themselves differentiated for force training.
"""

from .. import custom_kernels
from .registry import MessagePassingKernels


def envsum(sensitivities, features, pair_first, pair_second):
    """Build the environment [N, K, F] by summing outer products over neighbors.

    Each pair contributes sensitivities[p, k] * features[j, f] to env[i, k, f].
    Atoms with no neighbors have a zero environment.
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
    """Compute the sensitivity gradient [P, K] given the environment gradient and atom features.

    For each pair p and radial channel k, sum env[i, k, f] * features[j, f] over f.
    The result stays in the original pair order.
    """
    result = custom_kernels.indexmul(env.unsqueeze(2), features.unsqueeze(1).unsqueeze(2), pair_first, pair_second)
    return result.squeeze(3).squeeze(2)


def featsum(env, sense, pair_first, pair_second):
    """Compute the feature gradient [N, F] given the environment gradient and pair sensitivities.

    Each pair contributes the sum of sense[p, k] * env[i, k, f] over k to atom j.
    This reverses the usual direction of mixmsg: gather from i and accumulate onto j.
    """
    return mixmsg(sense, env, pair_first, pair_second)


def mixmsg(sense, premixed, pair_second, pair_first=None):
    """Form radial messages by contracting pair sensitivities with premixed atom features.

    Sum sense[p, k] * premixed[j, k, a] over k. Without pair_first, return one message
    per pair [P, A] for angsum. Otherwise sum directly onto atoms i and return [N, A].
    """
    n_atoms = None if pair_first is None else premixed.shape[0]
    result = custom_kernels.indexmul(
        sense.unsqueeze(1).unsqueeze(2), premixed.transpose(1, 2).unsqueeze(2), None, pair_second, pair_first, n_atoms
    )
    return result.squeeze(3).squeeze(1)


def angsum(angular, messages, pair_first, n_atoms):
    """Accumulate angularly weighted pair messages into tensor features [N, D, A].

    Both inputs are in pair order. Each pair contributes angular[p, d] * messages[p, a]
    to output[i, d, a]. Pass the full atom count as n_atoms to include isolated atoms.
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
