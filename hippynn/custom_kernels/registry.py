import warnings

from hippynn import settings
from hippynn.custom_kernels.env.autograd_wrapper import wrap_envops


class KernelRegistry:
    """
    Base class for a family of custom kernel operations.
    Each subclass keeps its own registry of implementations by name.
    """

    ops = ()  # Names of the operations provided by each implementation of this family.
    setting = None  # Name of the setting selecting the implementation of this family, required; see select_implementation.

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._registered_implementations = {}  # Registry for custom kernel implementations.

    def __init__(self, impl_name: str, *impls):
        """
        :param impl_name: name for implementation. Under "auto", the implementation with the active name is used; see select_implementation.
        :param impls: autograd-capable implementations of each operation in ``ops``.
        """
        if len(impls) != len(self.ops):
            raise TypeError(f"{type(self).__name__} requires implementations of {self.ops}")
        for op, impl in zip(self.ops, impls, strict=True):
            setattr(self, op, impl)
        self.register(impl_name)

    def register(self, impl_name: str):
        impl_name = impl_name.lower()
        if impl_name in self._registered_implementations:
            raise ValueError(f"Already have implementation of kernels named {impl_name}!")
        else:
            self._registered_implementations[impl_name] = self

    @classmethod
    def get_implementation(cls, impl_name):
        """

        :param impl_name:
        :return:
        :raises CustomKernelError: if implementation is not available or known.
        """
        from . import CustomKernelError
        try:
            impl = cls._registered_implementations[impl_name.lower()]
        except KeyError:
            raise CustomKernelError(f"Unavailable custom kernel implementation: {impl_name}")
        return impl

    @classmethod
    def get_available_implementations(cls, hidden=False):
        """
        Return the available implementations of the custom kernels.

        :param hidden: Show all implementations, even those which have no improved performance characteristics.
        :return:
        """

        return [k for k in cls._registered_implementations.keys() if hidden or not k.startswith("_")]

    @classmethod
    def select_implementation(cls, active):
        """
        Return the implementation selected by the setting of this family, which takes the same values as USE_CUSTOM_KERNELS.
        "auto" inherits `active`, using the pytorch implementation if this family does not implement it.

        :param active: implementation selected for all custom kernels.
        :return:
        :raises CustomKernelError: if the selected implementation is not available.
        """
        from . import CustomKernelError, _RECOMMENDED_CUSTOM_KERNELS

        impl_name = getattr(settings, cls.setting)
        if impl_name is False:
            impl_name = "pytorch"
        elif impl_name is True:
            recommended = [k for k in _RECOMMENDED_CUSTOM_KERNELS if k in cls._registered_implementations]
            if not recommended:
                raise CustomKernelError(f"Recommended {cls.__name__} are not available, but they were required by {cls.setting}")
            impl_name = recommended[0]
        elif impl_name == "auto":
            impl_name = active if active in cls._registered_implementations else "pytorch"
        return cls.get_implementation(impl_name)


class MessagePassingKernels(KernelRegistry):
    ops = ("envsum", "sensesum", "featsum")
    setting = "USE_ENV_KERNELS"

    def __new__(cls, impl_name: str, envsum_impl, sensesum_impl, featsum_impl, wrap=True,
                 compiler=None):
        """
        __new__ is specialized so handle the case where compilation errors.
        """
        if compiler is not None:
            try:
                envsum_impl, sensesum_impl, featsum_impl = \
                    map(compiler, (envsum_impl, sensesum_impl, featsum_impl))
            except Exception as e:    
                w = RuntimeWarning(*e.args)
                w.with_traceback(e.__traceback__)
                warnings.warn(w)
                warnings.warn(f"Compilation errored, custom kernel implementation '{impl_name}' will not be available.")
                return None
        return super().__new__(cls)



    def __init__(self, impl_name: str, envsum_impl, sensesum_impl, featsum_impl, wrap=True,
                 compiler=None,):
        """
        :param impl_name: name for implementation.
        :param envsum_impl: non-autograd-wrapped envsum implementation
        :param sensesum_impl: non-autograd-wrapped sensesum implementation
        :param featsum_impl: non-autograd-wrapped featsum implementation
        :param wrap: set to false if implementations are already autograd-capable.
        """

        
        self.envsum_impl = envsum_impl
        self.sensesum_impl = sensesum_impl
        self.featsum_impl = featsum_impl

        if wrap:
            envsum, sensesum, featsum = wrap_envops(envsum_impl, sensesum_impl, featsum_impl)
        else:
            envsum, sensesum, featsum = envsum_impl, sensesum_impl, featsum_impl

        self.envsum = envsum
        self.sensesum = sensesum
        self.featsum = featsum

        self.register(impl_name)


class TensorMessagePassingKernels(KernelRegistry):
    """Implementations of :func:`hippynn.custom_kernels.tensor_env.tensor_env_pytorch.tensor_envsum`."""

    ops = ("tensor_envsum",)
    setting = "USE_TENSOR_ENV_KERNELS"


class IndexMulKernels(KernelRegistry):
    """Implementations of :func:`hippynn.custom_kernels.indexed_bilinear.indexmul_pytorch.indexmul`."""

    ops = ("indexmul",)
    setting = "USE_INDEXMUL_KERNELS"


class PolynomialKernels(KernelRegistry):
    """Implementations of :func:`hippynn.custom_kernels.polynomials.polynomials_pytorch.calc_invariants`."""

    ops = ("hop_invariants",)
    setting = "USE_POLYNOMIAL_KERNELS"
