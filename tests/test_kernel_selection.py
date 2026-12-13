"""Package preferences, exact family overrides and changes to the active kernels."""

from unittest.mock import patch

import pytest

from hippynn import custom_kernels as kernels, settings
from hippynn.custom_kernels.registry import PolynomialKernels


def test_polynomial_selection():
    # Simulate partial installations without requiring a GPU or importing triton.
    class Polynomials(PolynomialKernels):
        pass

    pytorch = Polynomials("pytorch", object())
    numba = Polynomials("numba", object())
    previous = settings.USE_POLYNOMIAL_KERNELS
    try:
        settings.USE_POLYNOMIAL_KERNELS = "auto"
        with patch.object(kernels, "CUSTOM_KERNELS_AVAILABLE", ["pytorch", "numba", "triton"]):
            assert Polynomials.select_implementation("auto") is numba
            assert Polynomials.select_implementation("triton") is pytorch
            triton = Polynomials("triton", object())
            assert Polynomials.select_implementation("triton") is triton
            codegen = Polynomials("triton_codegen", object())
            assert Polynomials.select_implementation("triton") is codegen
            assert Polynomials.select_implementation("auto") is codegen
            assert Polynomials.select_implementation("pytorch") is pytorch
            settings.USE_POLYNOMIAL_KERNELS = "triton"
            assert Polynomials.select_implementation("triton") is triton
    finally:
        settings.USE_POLYNOMIAL_KERNELS = previous


def test_failed_selection_preserves_active_kernels():
    names = ("envsum", "sensesum", "featsum", "tensor_envsum", "indexmul", "hop_invariants", "CUSTOM_KERNELS_ACTIVE")
    previous = {name: getattr(kernels, name) for name in names}
    env, polynomial = settings.USE_ENV_KERNELS, settings.USE_POLYNOMIAL_KERNELS
    try:
        settings.USE_ENV_KERNELS = "_pytorch_raw" if kernels.envsum is not kernels.env_pytorch.envsum else "pytorch"
        settings.USE_POLYNOMIAL_KERNELS = "missing_polynomial_kernel"
        with pytest.raises(kernels.CustomKernelError, match="missing_polynomial_kernel"):
            kernels.set_custom_kernels(False)
        assert previous == {name: getattr(kernels, name) for name in names}
    finally:
        settings.USE_ENV_KERNELS, settings.USE_POLYNOMIAL_KERNELS = env, polynomial
