"""
Environment and premix operations as views of the active indexed bilinear contraction.

Singleton axes are added and removed with unsqueeze/squeeze, not indexing.
Indexing such as x[:, :, None] or y[..., 0] records Slice/Select backward nodes,
each of which allocates a zero tensor of the full input shape and copies into it.
That cost recurs when the backward passes are themselves differentiated for force training.
"""

from ... import custom_kernels
from ..registry import MessagePassingKernels


def _outer(x, z, pair_second, pair_first, n_atoms):
    return custom_kernels.indexmul(
        x.unsqueeze(2).unsqueeze(3), z.unsqueeze(2).unsqueeze(3), None, pair_second, pair_first, n_atoms
    ).squeeze(3)


def envsum(sensitivities, features, pair_first, pair_second):
    return _outer(sensitivities, features, pair_second, pair_first, features.shape[0])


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
    return _outer(angular, messages, None, pair_first, n_atoms)


indexmul_env_kernels = MessagePassingKernels("indexmul", envsum, sensesum, featsum, wrap=False)
