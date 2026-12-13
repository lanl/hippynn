"""
Custom kernels for the HIP-NN interaction sum and HIP-HOP-NN invariants.

This module provides implementations in pytorch, numba, cupy, and triton.

Pytorch implementations take extra memory, but launch faster than numba kernels.
Numba kernels use far less memory, but do come with some launching overhead on GPUs.
Cupy kernels only work on the GPU, but are faster than numba.
Cupy kernels require numba for CPU operations.
Triton custom kernels only work on the GPU, and are generaly faster than CUPY.
Triton kernels revert to numba or pytorch as available on module import.

On import, this module attempts to set the custom kernels as specified by the
user in hippynn.settings.

See the :doc:`/user_guide/ckernels` section of the documentation for more information.

Depending on your available packages, you may have the following options:

* "pytorch": dense pytorch operations.
* "sparse": sparse pytorch operations. Can be faster than pure pytorch for large
  enough systems, and will not require as much memory.
  May require latest pytorch version. Cannot cover all circumstances; should error
  if encountering a result that this implementation cannot cover..
* "numba": numba implementation of custom kernels, beats pytorch-based kernels.
* "cupy": cupy implementation of custom kernels, better than numba
* "indexmul": computes envsum, sensesum and featsum using the implementation of indexmul selected by USE_INDEXMUL_KERNELS.
* "triton": triton-based custom kernels, uses auto-tuning and the triton compiler.
  This is usually the best option.

The available packages are listed in :data:`hippynn.custom_kernels.CUSTOM_KERNELS_AVAILABLE`.
For individual implementations, see e.g. :meth:`MessagePassingKernels.get_available_implementations`.
The global selection is stored in :data:`hippynn.custom_kernels.CUSTOM_KERNELS_ACTIVE`.

For more information, see :doc:`/user_guide/ckernels`

"""
# Dev notes:
# To register your kernels, import the appropriate class from registry.py and
# make an instance of it in your implementation file. For example, for envsum,
# sensesum and featsum, make a MessagePassingKernels object.
# Add an import for your module in populate_custom_kernel_availability().
# If the implementation has additional requirements, raise ImportError with
# an explanation. We warn the user and continue with the other implementations.
#
# Add names which can be passed to set_custom_kernels to _POSSIBLE_CUSTOM_KERNELS.
# If you use the same name in another family, e.g. "triton" for PolynomialKernels,
# set_custom_kernels will select it as well unless the user specifies otherwise.
import warnings
from contextlib import contextmanager
from typing import Union
import torch
from .. import settings
from .registry import MessagePassingKernels, TensorMessagePassingKernels, IndexMulKernels, PolynomialKernels
from .env import env_pytorch
from .indexed_bilinear import indexmul_pytorch
from . import indexmul_operations  # Registers envsum, sensesum and featsum using indexmul.
from .tensor_env import tensor_env_pytorch
from .polynomials import polynomials_pytorch
from .schedules import interaction_sum


class CustomKernelError(Exception):
    pass


@contextmanager
def _warn_on_import_error(implementation):
    """Once the package is available, report failures to import individual implementations."""
    try:
        yield
    except ImportError as error:
        warnings.warn(f"Could not import {implementation} kernels: {error}", stacklevel=3)


def populate_custom_kernel_availability():
    """
    Import the kernel implementations and update :data:`CUSTOM_KERNELS_AVAILABLE`.

    :return: the available packages, not necessarily available for every family of kernels
    """
    available = ["pytorch"]
    with _warn_on_import_error("pytorch sparse environment"):
        from .env import env_sparse

    try:
        import numba
    except ImportError:
        pass
    else:
        available.append("numba")
        with _warn_on_import_error("numba environment"):
            from .env import env_numba
        with _warn_on_import_error("numba atomic environment"):
            from .env import env_atomic
        with _warn_on_import_error("numba indexmul"):
            from .indexed_bilinear import indexmul_numba
        with _warn_on_import_error("numba polynomial"):
            from .polynomials import polynomials_numba

    # Neither cupy nor triton provides CPU kernels.
    if torch.cuda.is_available():
        try:
            import cupy
        except ImportError:
            pass
        else:
            available.append("cupy")
            with _warn_on_import_error("cupy environment"):
                from .env import env_cupy

        try:
            import triton
        except ImportError:
            pass
        else:
            capability = torch.cuda.get_device_capability()
            if capability[0] <= 6:
                warnings.warn(f"Triton does not support GPU compute capability {capability}.", stacklevel=2)
            else:
                available.append("triton")
                with _warn_on_import_error("triton environment"):
                    from .env import env_triton
                with _warn_on_import_error("triton indexmul"):
                    from .indexed_bilinear import indexmul_triton
                with _warn_on_import_error("triton tensor environment"):
                    from .tensor_env import tensor_env_triton
                with _warn_on_import_error("triton polynomial"):
                    from .polynomials import polynomials_triton

    CUSTOM_KERNELS_AVAILABLE[:] = available
    return CUSTOM_KERNELS_AVAILABLE


def set_custom_kernels(active: Union[bool, str] = True) -> str:
    """
    Activate or deactivate custom kernels for interaction.

    This function changes the global variables:
        - :func:`hippynn.custom_kernels.envsum`
        - :func:`hippynn.custom_kernels.sensesum`
        - :func:`hippynn.custom_kernels.featsum`
        - :func:`hippynn.custom_kernels.tensor_envsum`
        - :func:`hippynn.custom_kernels.indexmul`
        - :func:`hippynn.custom_kernels.hop_invariants`

    For example, if you set ``active`` to "triton", we use the triton
    implementation of each of these functions if available, and otherwise
    pytorch. You can select the implementations separately by changing
    ``USE_ENV_KERNELS``, ``USE_TENSOR_ENV_KERNELS``, ``USE_INDEXMUL_KERNELS`` or
    ``USE_POLYNOMIAL_KERNELS`` before calling this function. See :doc:`/user_guide/settings`
    for the options available for each set of kernels.

    Special non-implementation-name values are:
        - True: - Use the best GPU kernel from recommended implementations, error if none are available.
        - False: - equivalent to "pytorch"
        - "auto": - Equivalently to True if recommended is available, else equivalent to "pytorch"

    :param active: implementation name to activate
    :return: active, actual implementation selected.
    """
    populate_custom_kernel_availability()

    global envsum, sensesum, featsum, tensor_envsum, indexmul, hop_invariants, CUSTOM_KERNELS_ACTIVE

    if active is False:
        active = "pytorch"

    if isinstance(active, str):
        active = active.lower()

    if active not in _POSSIBLE_CUSTOM_KERNELS:
        warnings.warn(f"Using non-standard custom kernel implementation: {active}")

    # Our goal is that this if-block is to handle the cases for values in the range of
    # [True, "auto"] and turn them into the suitable actual implementation.
    if any((impl in CUSTOM_KERNELS_AVAILABLE) for impl in _RECOMMENDED_CUSTOM_KERNELS):
        # If recommended custom kernels are available,
        # then True reverts to "auto" and "False" reverts to "pytorch".
        if active is True:
            active = "auto"
        if active == "auto":
            for impl_case in _RECOMMENDED_CUSTOM_KERNELS:
                if impl_case in CUSTOM_KERNELS_AVAILABLE:
                    active = impl_case
                    break  # exit the for loop, we found the best choice.
    else:
        # In this case, no recommended kernel is available.
        # Use pytorch if active=="auto", and error if active==True.
        if active == "auto":
            warnings.warn(
                "triton, cupy and numba are not available: "
                "Custom kernels will be disabled and performance may be degraded.\n"
                "To silence this warning, set HIPPYNN_USE_CUSTOM_KERNELS=False", stacklevel=2)
            active = "pytorch"
        elif active is True:
            # The user explicitly set a custom kernel implementation to true, but no recommended ones.
            raise CustomKernelError(
                "Triton, numba and cupy were not found. " +
                f"Recommended custom kernels are not available, "
                f"but they were required by library setting: {active}")

    # In addition to package names we accept individual environment implementations, e.g. sparse.
    if active not in CUSTOM_KERNELS_AVAILABLE and active not in MessagePassingKernels.get_available_implementations(hidden=True):
        raise CustomKernelError(f"Unavailable custom kernel implementation: {active}")
    env_kernels = MessagePassingKernels.select_implementation(active)
    envsum = env_kernels.envsum
    sensesum = env_kernels.sensesum
    featsum = env_kernels.featsum
    tensor_envsum = TensorMessagePassingKernels.select_implementation(active).tensor_envsum
    indexmul = IndexMulKernels.select_implementation(active).indexmul
    hop_invariants = PolynomialKernels.select_implementation(active).hop_invariants
    CUSTOM_KERNELS_ACTIVE = active

    return active


CUSTOM_KERNELS_AVAILABLE = []  #: Packages available for custom kernels on this system.

_POSSIBLE_CUSTOM_KERNELS = (
    True,
    False,
    "triton",
    "numba",
    "cupy",
    "pytorch",
    "sparse",
    "indexmul",
    "auto",  # This means, if possible, use order in _RECOMMENDED_CUSTOM_KERNELS below.
)

# These are in order of preference! If you change the order, you change the default for "auto".
_RECOMMENDED_CUSTOM_KERNELS = (
    "triton",
    "numba",
    "cupy",
)

try_custom_kernels = settings.USE_CUSTOM_KERNELS

CUSTOM_KERNELS_ACTIVE = None  #: Which custom kernel implementation is currently active.

envsum = None  #: See :func:`hippynn.custom_kernels.env.env_pytorch.envsum` for more information.
sensesum = None  #: See :func:`hippynn.custom_kernels.env.env_pytorch.sensesum` for more information.
featsum = None  #: See :func:`hippynn.custom_kernels.env.env_pytorch.featsum` for more information.
tensor_envsum = None  #: See :func:`hippynn.custom_kernels.tensor_env.tensor_env_pytorch.tensor_envsum` for more information.
indexmul = None  #: See :func:`hippynn.custom_kernels.indexed_bilinear.indexmul_pytorch.indexmul` for more information.
hop_invariants = None  #: See :func:`hippynn.custom_kernels.polynomials.polynomials_pytorch.calc_invariants` for more information.

try:
    set_custom_kernels(try_custom_kernels)
except CustomKernelError as eee:
    raise  # We re-raise custom kernel releated errors.
except Exception as ee:
    warnings.warn(f"Custom kernels are disabled due to an unexpected error:\n"
                  f"\t{ee}", stacklevel=2)
    del ee
    # Since we don't know what caused the error in the above,
    # let's not re-call the function.
    envsum = env_pytorch.envsum
    sensesum = env_pytorch.sensesum
    featsum = env_pytorch.featsum
    tensor_envsum = tensor_env_pytorch.tensor_envsum
    indexmul = indexmul_pytorch.indexmul
    hop_invariants = polynomials_pytorch.calc_invariants
    CUSTOM_KERNELS_ACTIVE = False

del try_custom_kernels
