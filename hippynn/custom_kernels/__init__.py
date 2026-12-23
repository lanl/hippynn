"""
Custom kernels for the HIP-NN interaction sum and HIP-HOP-NN invariants.

This module provides implementations in pytorch, numba, cupy, and triton,
and of indexmul and the polynomials in Metal (``"mps"``) for Apple GPUs.

Pytorch implementations take extra memory, but launch faster than numba kernels.
Numba kernels use far less memory, but do come with some launching overhead on GPUs.
For the ordinary environment sums, we recommend triton on the GPU and numba on
the CPU. The triton and mps implementations use numba on the CPU if it is available,
and pytorch otherwise. We need numba to import the cupy implementation.

On import, this module attempts to set the custom kernels as specified by the
user in hippynn.settings.

The available backends are listed in :data:`hippynn.custom_kernels.CUSTOM_KERNELS_AVAILABLE`.
With automatic selection, :data:`hippynn.custom_kernels.CUSTOM_KERNELS_ACTIVE` gives the
preferred backend, but we may use other backends for individual families of kernels.

For individual implementations, see e.g. :meth:`MessagePassingKernels.get_available_implementations`.
Use ``USE_ENV_KERNELS`` rather than ``USE_CUSTOM_KERNELS`` to select ``"sparse"`` or ``"indexmul"``
for envsum, sensesum and featsum. Set ``USE_INDEXMUL_KERNELS`` to ``"sparse"`` to use
sparse pytorch matrix multiplication for indexmul. For tensor_envsum we prefer ``"triton_indexmul"``
when available. Set ``USE_TENSOR_ENV_KERNELS`` to ``"envsum"`` to use the ordinary envsum.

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
# list in registry.py. Start the name with the package name, e.g. triton_codegen,
# except for sparse, which is part of pytorch but selected only on auto or by name.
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
from .polynomials.autograd_wrapper import clear_polynomial_cache as _clear_polynomial_cache
from .interaction_sums import interaction_sum, _schedule_cache
from . import utils


class CustomKernelError(Exception):
    pass


@contextmanager
def _try_kernel_import(package, kernel):
    """If one kernel fails to import, warn the user and try the other implementations."""
    try:
        yield
    except Exception as error:
        warnings.warn(
            f"{package} is installed, but the kernel {kernel!r} could not be used due to {type(error).__name__}: {error}",
            stacklevel=3,
        )


def populate_custom_kernel_availability():
    """
    Import the kernel implementations and update :data:`CUSTOM_KERNELS_AVAILABLE`.

    :return: the available packages, not necessarily available for every family of kernels
    """
    available = ["pytorch"]
    with _try_kernel_import("PyTorch", "env_sparse"):
        from .env import env_sparse
    with _try_kernel_import("PyTorch", "indexmul_sparse"):
        from .indexed_bilinear import indexmul_sparse

    try:
        import numba
    except ImportError:
        pass
    else:
        available.append("numba")
        with _try_kernel_import("Numba", "env_numba"):
            from .env import env_numba
        with _try_kernel_import("Numba", "env_atomic"):
            from .env import env_atomic
        with _try_kernel_import("Numba", "indexmul_numba"):
            from .indexed_bilinear import indexmul_numba
        with _try_kernel_import("Numba", "polynomials_numba"):
            from .polynomials import polynomials_numba

    # Neither cupy nor triton provides CPU kernels.
    if torch.cuda.is_available():
        try:
            import cupy
        except ImportError:
            pass
        else:
            available.append("cupy")
            with _try_kernel_import("CuPy", "env_cupy"):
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
                with _try_kernel_import("Triton", "env_triton"):
                    from .env import env_triton
                with _try_kernel_import("Triton", "indexmul_triton"):
                    from .indexed_bilinear import indexmul_triton
                with _try_kernel_import("Triton", "tensor_env_triton"):
                    from .tensor_env import tensor_env_triton
                with _try_kernel_import("Triton", "polynomials_triton"):
                    from .polynomials import polynomials_triton
                if torch.version.hip is None:
                    with _try_kernel_import("Triton", "polynomials_codegen"):
                        from .polynomials import polynomials_codegen

    # Apple GPUs. PyTorch compiles the Metal shaders, so there is no extra package to import.
    if torch.backends.mps.is_available():
        available.append("mps")
        with _try_kernel_import("PyTorch MPS", "indexmul_mps"):
            from .indexed_bilinear import indexmul_mps
        with _try_kernel_import("PyTorch MPS", "polynomials_mps"):
            from .polynomials import polynomials_mps

    CUSTOM_KERNELS_AVAILABLE[:] = available
    return CUSTOM_KERNELS_AVAILABLE


def set_custom_kernels(active: Union[bool, str] = True) -> str:
    """
    Select the custom kernels for the interaction sum and HIP-HOP-NN invariants.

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
    before calling this function. To use the current value of ``USE_CUSTOM_KERNELS``,
    pass it as the argument ``active``. See :doc:`/user_guide/settings`.

    :param active: package name or ``"auto"``. True (the default) requires at least one
        recommended implementation from triton, cupy, mps or numba. False is equivalent to ``"pytorch"``.
    :return: the selected package. With automatic selection we report the first package
        with a recommended implementation, in order of preference: triton, cupy, mps, numba, pytorch.
    :raises CustomKernelError: if a required package or implementation is unavailable
    """
    populate_custom_kernel_availability()

    global envsum, sensesum, featsum, tensor_envsum, indexmul, hop_invariants, CUSTOM_KERNELS_ACTIVE

    if active is False:
        active = "pytorch"

    if isinstance(active, str):
        active = active.lower()

    if active is True or active == "auto":
        # Report the preferred backend with at least one recommended implementation.
        # Still pass "auto" to each family: if e.g. only the triton polynomials
        # failed to import, we can use numba for those and triton for the rest.
        families = MessagePassingKernels, TensorMessagePassingKernels, IndexMulKernels, PolynomialKernels
        recommended = {
            name.partition("_")[0] for family in families for name in family.get_available_implementations() if name in family.recommended
        }
        backend = next(
            pkg for pkg in ("triton", "cupy", "mps", "numba", "pytorch") if pkg in recommended and pkg in CUSTOM_KERNELS_AVAILABLE
        )
        if backend == "pytorch":
            if active is True:
                raise CustomKernelError("Custom kernels were required, but no recommended acceleration is available.")
            warnings.warn(
                "Only pytorch kernels are available. Performance may be degraded.\n"
                "To silence this warning, set HIPPYNN_USE_CUSTOM_KERNELS=False",
                stacklevel=2,
            )
        active = "auto"
    elif active in CUSTOM_KERNELS_AVAILABLE:
        backend = active
    else:
        raise CustomKernelError(f"Unknown or unavailable custom kernel backend: {active}. Available backends: {CUSTOM_KERNELS_AVAILABLE}")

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
    CUSTOM_KERNELS_ACTIVE = backend

    return backend


def clear_caches():
    """Clear sorted pairs, interaction schedules, polynomial tables and evaluators, and triton tuning choices.

    Call between calculations, e.g. after changing ``INTERACTION_SCHEDULE`` or
    ``TRITON_AUTOTUNE``. This does not remove compiled kernels or timings on disk.
    Rebuild compiled calculations that refer to cached polynomials.
    """
    with utils._DEVICE_CONTEXT_LOCK:
        utils.clear_pair_cache()
        _schedule_cache.clear()
        _clear_polynomial_cache()
        for tuner in utils._triton_autotuners:
            tuner.cache.clear()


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
    CUSTOM_KERNELS_ACTIVE = "pytorch"
