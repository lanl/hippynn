"""
Pure pytorch implementation of tensor_envsum.
"""
from functools import partial

from ... import custom_kernels
from ..indexmul_operations import envsum as indexmul_envsum
from ..registry import TensorMessagePassingKernels


def tensor_envsum(tensors, sense, features, pair_first, pair_second, *, envsum=None):
    """
    Computes the outer product of the tensor components and sensitivities of
    each pair and uses the result in place of the sensitivities in envsum.

    Note that we store this product for all pairs, but can still use a custom
    kernel for :func:`hippynn.custom_kernels.envsum`.

    See the :doc:`/user_guide/ckernels` section of the documentation for more information.

    :param tensors: (n_pairs, n_tensor) floating point tensor
    :param sense: (n_pairs, n_sensitivities) floating point tensor
    :param features: (n_atoms, n_features) floating point tensor
    :param pair_first: (n_pairs,) index tensor indicating first atom of pair
    :param pair_second: (n_pairs,) index tensor indicating second atom of pair
    :param envsum: sum over neighbors, by default the active envsum implementation
    :return: env ``(n_atoms, n_tensor * n_sensitivities, n_features)`` floating point tensor
    """
    if envsum is None:
        envsum = custom_kernels.envsum
    pair_sense = (tensors.unsqueeze(2) * sense.unsqueeze(1)).flatten(1)
    return envsum(pair_sense, features, pair_first, pair_second)


pytorch_tensor_kernels = TensorMessagePassingKernels("pytorch", tensor_envsum)
envsum_tensor_kernels = TensorMessagePassingKernels("envsum", tensor_envsum)
indexmul_tensor_kernels = TensorMessagePassingKernels("indexmul", partial(tensor_envsum, envsum=indexmul_envsum))
