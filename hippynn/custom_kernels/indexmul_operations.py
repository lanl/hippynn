"""
Implementations of envsum, sensesum, featsum, mixmsg, angsum and angdot using indexmul.

For envsum, sensesum and featsum we use n_nu sensitivities and n_feat features.
For mixmsg and angsum we use the notation of the interaction layer, i.e. n_dist
radial sensitivities, nf_out output features and n_tensor tensor components.

The derivatives of each operation can be written in terms of the others. For pair p
with first atom i and second atom j, if G is the gradient of the loss with respect
to the output, we have::

    envsum(S, Z, i, j):    dS = sensesum(G, Z, i, j)    dZ = featsum(G, S, i, j)
    sensesum(E, Z, i, j):  dE = envsum(G, Z, i, j)      dZ = featsum(E, G, i, j)
    featsum(E, S, i, j):   dE = envsum(S, G, i, j)      dS = sensesum(E, G, i, j)

    mixmsg(S, Q, j):       dS = mixmsg(G, Q^T, j)       dQ = angsum(S, G, j)
    angsum(T, M, i):       dT = angdot(G, M, i)         dM = angdot(G^T, T, i)
    angdot(Y, M, i):       dY = angsum(G, M, i)         dM = mixmsg(G, Y, i)

where ^T interchanges the last two indices of a per-atom tensor, and we omit the
number of atoms passed to angsum. The first three operations are closed among
themselves. For mixmsg and angsum we need one more, angdot. The backwards pass
itself calls indexmul directly; we name angdot so that we can test and time it.

See the :doc:`/user_guide/ckernels` section of the documentation for more information.
"""

from .. import custom_kernels
from .registry import MessagePassingKernels


# Note: We use unsqueeze and squeeze rather than indexing, e.g. x[:, :, None] or y[..., 0].
# In the backwards pass for a slice or a selection, pytorch can allocate a tensor of zeros
# as large as the input and copy the gradient into it. We pay for this again when we
# differentiate the backwards pass in training to forces.
def envsum(sensitivities, features, pair_first, pair_second, *, indexmul=None):
    """
    Computes the outer product of the sensitivities of each pair with the features
    of the atom at pair_second, accumulating the result onto pair_first.
    The environment of an atom with no neighbors is zero.

    :param sensitivities: (n_pairs, n_nu) floating point tensor
    :param features: (n_atoms, n_feat) floating point tensor
    :param pair_first: (n_pairs,) index tensor indicating first atom of pair
    :param pair_second: (n_pairs,) index tensor indicating second atom of pair
    :param indexmul: indexed bilinear product, by default the active indexmul implementation
    :return: env (n_atoms, n_nu, n_feat) floating point tensor
    """
    if indexmul is None:
        indexmul = custom_kernels.indexmul
    result = indexmul(
        x=sensitivities.unsqueeze(2).unsqueeze(3),
        z=features.unsqueeze(2).unsqueeze(3),
        alpha=None,
        beta=pair_second,
        gamma=pair_first,
        output_size=features.shape[0],
    )
    return result.squeeze(3)


def sensesum(env, features, pair_first, pair_second, *, indexmul=None):
    """
    Computes the inner product of the environment at pair_first with the features
    from pair_second, summing over feature indices. There is one result for each
    pair, in the original order of the pairs.

    :param env: (n_atoms, n_nu, n_feat) floating point tensor
    :param features: (n_atoms, n_feat) floating point tensor
    :param pair_first: (n_pairs,) index tensor indicating first atom of pair
    :param pair_second: (n_pairs,) index tensor indicating second atom of pair
    :param indexmul: indexed bilinear product, by default the active indexmul implementation
    :return: sense (n_pairs, n_nu) floating point tensor
    """
    if indexmul is None:
        indexmul = custom_kernels.indexmul
    result = indexmul(
        x=env.unsqueeze(2),
        z=features.unsqueeze(1).unsqueeze(2),
        alpha=pair_first,
        beta=pair_second,
        gamma=None,
        output_size=None,
    )
    return result.squeeze(3).squeeze(2)


def featsum(env, sense, pair_first, pair_second, *, indexmul=None):
    """
    Computes the inner product of the sensitivities with the environment at pair_first,
    summing over sensitivity indices and accumulating the result onto pair_second.

    :param env: (n_atoms, n_nu, n_feat) floating point tensor
    :param sense: (n_pairs, n_nu) floating point tensor
    :param pair_first: (n_pairs,) index tensor indicating first atom of pair
    :param pair_second: (n_pairs,) index tensor indicating second atom of pair
    :param indexmul: indexed bilinear product, by default the active indexmul implementation
    :return: feat (n_atoms, n_feat) floating point tensor
    """
    if indexmul is None:
        indexmul = custom_kernels.indexmul
    result = indexmul(
        x=sense.unsqueeze(1).unsqueeze(2),
        z=env.transpose(1, 2).unsqueeze(2),
        alpha=None,
        beta=pair_first,
        gamma=pair_second,
        output_size=env.shape[0],
    )
    return result.squeeze(3).squeeze(1)


def mixmsg(sense, premixed, pair_second, *, indexmul=None):
    """
    Computes the inner product of the radial sensitivities with the features from
    pair_second, after multiplication of the features by the interaction weights.
    The sum is over the radial sensitivity indices, with one message per pair.

    :param sense: (n_pairs, n_dist) floating point tensor
    :param premixed: (n_atoms, n_dist, nf_out) floating point tensor
    :param pair_second: (n_pairs,) index tensor indicating second atom of pair
    :param indexmul: indexed bilinear product, by default the active indexmul implementation
    :return: messages (n_pairs, nf_out) floating point tensor
    """
    if indexmul is None:
        indexmul = custom_kernels.indexmul
    result = indexmul(
        x=sense.unsqueeze(1).unsqueeze(2),
        z=premixed.transpose(1, 2).unsqueeze(2),
        alpha=None,
        beta=pair_second,
        gamma=None,
        output_size=None,
    )
    return result.squeeze(3).squeeze(1)


def angsum(angular, messages, pair_first, n_atoms, *, indexmul=None):
    """
    Computes the outer product of the angular components of each pair with the
    message for that pair, accumulating the result onto pair_first.

    :param angular: (n_pairs, n_tensor) floating point tensor
    :param messages: (n_pairs, nf_out) floating point tensor as computed by mixmsg
    :param pair_first: (n_pairs,) index tensor indicating first atom of pair
    :param n_atoms: number of atoms, including atoms with no neighbors
    :param indexmul: indexed bilinear product, by default the active indexmul implementation
    :return: tensor features (n_atoms, n_tensor, nf_out) floating point tensor
    """
    if indexmul is None:
        indexmul = custom_kernels.indexmul
    result = indexmul(
        x=angular.unsqueeze(2).unsqueeze(3),
        z=messages.unsqueeze(2).unsqueeze(3),
        alpha=None,
        beta=None,
        gamma=pair_first,
        output_size=n_atoms,
    )
    return result.squeeze(3)


def angdot(tensor_features, pair_values, pair_first, *, indexmul=None):
    """
    Computes the inner product of the tensor features at pair_first with a quantity
    given for each pair, summing over the last index. There is one result for each pair.

    This is the derivative of angsum: with the messages as the pair values we obtain
    the derivative with respect to the angular components, and with the angular components
    (interchanging the last two indices of the tensor features) the derivative with
    respect to the messages.

    :param tensor_features: (n_atoms, n_out, n_sum) floating point tensor, e.g. the gradient of the output of angsum
    :param pair_values: (n_pairs, n_sum) floating point tensor
    :param pair_first: (n_pairs,) index tensor indicating first atom of pair
    :param indexmul: indexed bilinear product, by default the active indexmul implementation
    :return: (n_pairs, n_out) floating point tensor
    """
    if indexmul is None:
        indexmul = custom_kernels.indexmul
    result = indexmul(
        x=tensor_features.unsqueeze(2),
        z=pair_values.unsqueeze(1).unsqueeze(2),
        alpha=pair_first,
        beta=None,
        gamma=None,
        output_size=None,
    )
    return result.squeeze(3).squeeze(2)


indexmul_env_kernels = MessagePassingKernels("indexmul", envsum, sensesum, featsum, wrap=False)
