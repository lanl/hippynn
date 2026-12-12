"""
Environment and premix operations as views of the active indexed bilinear contraction.

Singleton axes are added and removed with unsqueeze/squeeze, not indexing.
Indexing such as x[:, :, None] or y[..., 0] records Slice/Select backward nodes,
each of which allocates a zero tensor of the full input shape and copies into it.
That cost recurs when the backward passes are themselves differentiated for force training.
"""

from ... import custom_kernels
from ..registry import MessagePassingKernels


def envsum(sensitivities, features, pair_first, pair_second):
    # Sensitivities are per pair; gather the neighboring atom's features.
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
    result = custom_kernels.indexmul(env.unsqueeze(2), features.unsqueeze(1).unsqueeze(2), pair_first, pair_second)
    return result.squeeze(3).squeeze(2)


def featsum(env, sense, pair_first, pair_second):
    return mixmsg(sense, env, pair_first, pair_second)


def mixmsg(sense, premixed, pair_second, pair_first=None):
    """Contract sensitivities with premixed features; optionally sum directly onto atoms."""
    n_atoms = None if pair_first is None else premixed.shape[0]
    result = custom_kernels.indexmul(
        sense.unsqueeze(1).unsqueeze(2), premixed.transpose(1, 2).unsqueeze(2), None, pair_second, pair_first, n_atoms
    )
    return result.squeeze(3).squeeze(1)


def angsum(angular, messages, pair_first, n_atoms):
    # Both angular components and messages already have one row per pair.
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
