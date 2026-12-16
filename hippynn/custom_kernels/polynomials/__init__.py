"""
Implementations of hop_invariants for computing rotational invariants in HIP-HOP-NN.

See :mod:`hippynn.custom_kernels` and the :doc:`/user_guide/ckernels` section of the documentation.
"""

PYTORCH_L_MAX = 1  #: For l_max at or below this value there are so few invariants that pytorch is faster.
