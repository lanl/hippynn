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
# For automatic selection, add your implementation to the family's recommended
# list in registry.py. Start the name with the package name, e.g. triton_codegen.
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
from .polynomials.autograd_wrapper import clear_polynomial_cache
from .interaction_sums import clear_schedule_cache, interaction_sum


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
                if torch.version.hip is None:
                    with _warn_on_import_error("triton_codegen polynomial"):
                        from .polynomials import polynomials_codegen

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

    With ``"auto"`` we use the first available recommendation for each family.
    If you specify a package, e.g. ``"triton"``, we consider only implementations
    using that package, reverting to pytorch if necessary. For example, for the
    polynomials we try ``"triton_codegen"`` before ``"triton"``.

    You can select particular implementations by changing ``USE_ENV_KERNELS``,
    ``USE_TENSOR_ENV_KERNELS``, ``USE_INDEXMUL_KERNELS`` or ``USE_POLYNOMIAL_KERNELS``
    before calling this function. See :doc:`/user_guide/settings`.

    :param active: package name or ``"auto"``. True requires an available accelerator;
        False is equivalent to ``"pytorch"``.
    :return: the global selection, which can be ``"auto"`` when families choose independently
    """
    populate_custom_kernel_availability()

    global envsum, sensesum, featsum, tensor_envsum, indexmul, hop_invariants, CUSTOM_KERNELS_ACTIVE

    if active is False:
        active = "pytorch"

    if isinstance(active, str):
        active = active.lower()

    families = MessagePassingKernels, TensorMessagePassingKernels, IndexMulKernels, PolynomialKernels
    if active is True or active == "auto":
        # True requires at least one accelerated implementation, not one for every family.
        accelerated = any(
            name != "pytorch" and name in family.recommended for family in families for name in family.get_available_implementations()
        )
        if not accelerated:
            if active is True:
                raise CustomKernelError("Custom kernels were required, but no recommended acceleration is available.")
            warnings.warn(
                "No recommended custom kernels are available. Performance may be degraded.\n"
                "To silence this warning, set HIPPYNN_USE_CUSTOM_KERNELS=False",
                stacklevel=2,
            )
        active = "auto"
    elif active not in CUSTOM_KERNELS_AVAILABLE:
        # We also accept individual implementation names such as "sparse".
        if not any(active in family.get_available_implementations(hidden=True) for family in families):
            raise CustomKernelError(f"Unavailable custom kernel package or implementation: {active}")

    # A bad setting in any family should leave all the previous selections in place.
    env_kernels = MessagePassingKernels.select_implementation(active)
    tensor_kernels = TensorMessagePassingKernels.select_implementation(active)
    indexmul_kernels = IndexMulKernels.select_implementation(active)
    polynomial_kernels = PolynomialKernels.select_implementation(active)

    envsum = env_kernels.envsum
    sensesum = env_kernels.sensesum
    featsum = env_kernels.featsum
    tensor_envsum = tensor_kernels.tensor_envsum
    indexmul = indexmul_kernels.indexmul
    hop_invariants = polynomial_kernels.hop_invariants
    CUSTOM_KERNELS_ACTIVE = active

    return active


CUSTOM_KERNELS_AVAILABLE = []  #: Packages available for custom kernels on this system.

CUSTOM_KERNELS_ACTIVE = None  #: Global selection, before applying the individual kernel settings.

envsum = None  #: See :func:`hippynn.custom_kernels.env.env_pytorch.envsum` for more information.
sensesum = None  #: See :func:`hippynn.custom_kernels.env.env_pytorch.sensesum` for more information.
featsum = None  #: See :func:`hippynn.custom_kernels.env.env_pytorch.featsum` for more information.
tensor_envsum = None  #: See :func:`hippynn.custom_kernels.tensor_env.tensor_env_pytorch.tensor_envsum` for more information.
indexmul = None  #: See :func:`hippynn.custom_kernels.indexed_bilinear.indexmul_pytorch.indexmul` for more information.
hop_invariants = None  #: See :func:`hippynn.custom_kernels.polynomials.polynomials_pytorch.calc_invariants` for more information.

try:
    set_custom_kernels(settings.USE_CUSTOM_KERNELS)
except CustomKernelError:
    raise
except Exception as error:
    warnings.warn(f"Custom kernels are disabled due to an unexpected error:\n\t{error}", stacklevel=2)
    # Since we don't know what caused the error in the above,
    # let's not re-call the function.
    envsum = env_pytorch.envsum
    sensesum = env_pytorch.sensesum
    featsum = env_pytorch.featsum
    tensor_envsum = tensor_env_pytorch.tensor_envsum
    indexmul = indexmul_pytorch.indexmul
    hop_invariants = polynomials_pytorch.calc_invariants
    CUSTOM_KERNELS_ACTIVE = False
