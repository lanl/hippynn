from hippynn import settings
from hippynn.custom_kernels.env.autograd_wrapper import wrap_envops


class KernelRegistry:
    """
    Base class for registering implementations of a family of custom kernels.
    For example, MessagePassingKernels keeps track of the implementations of
    envsum, sensesum and featsum. The same name, e.g. "triton", can be used
    in several families.
    """

    ops = ()  # Names of the functions to provide, in order.
    setting = None  # Each subclass must specify which setting to use, e.g. USE_ENV_KERNELS.
    recommended = ("pytorch",)  # In order of preference, with pytorch last.

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._registered_implementations = {}  # Registry for custom kernel implementations.

    def __init__(self, impl_name: str, *impls):
        """
        :param impl_name: name of the implementation
        :param impls: functions supporting pytorch autograd, in the order given by ``ops``
        """
        if len(impls) != len(self.ops):
            raise TypeError(f"{type(self).__name__} requires implementations of {self.ops}")
        for op, impl in zip(self.ops, impls, strict=True):
            setattr(self, op, impl)
        self.register(impl_name)

    @classmethod
    def _check_name(cls, impl_name):
        if impl_name.lower() in cls._registered_implementations:
            raise ValueError(f"Already have implementation of kernels named {impl_name}!")

    def register(self, impl_name: str):
        self._check_name(impl_name)
        self._registered_implementations[impl_name.lower()] = self

    @classmethod
    def get_implementation(cls, impl_name):
        """
        Look up an implementation by name, irrespective of the kernel settings.

        :param impl_name: name of the implementation
        :return: the registered implementation of this family of kernels
        :raises CustomKernelError: if the implementation is not available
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

        :param hidden: include implementations whose names start with an underscore
        :return: list of names of the available implementations
        """

        return [k for k in cls._registered_implementations.keys() if hidden or not k.startswith("_")]

    @classmethod
    def select_implementation(cls, active):
        """
        Selects the implementation to use for this family of kernels.

        With the default setting of "auto", use the first available recommendation
        for the requested package. If no package was specified, consider them all.
        An explicit family setting selects one particular implementation instead.

        :param active: global selection passed to set_custom_kernels
        :return: the selected implementation for this family
        :raises CustomKernelError: if a required implementation is not available
        """
        from . import CUSTOM_KERNELS_AVAILABLE, CustomKernelError

        choice = getattr(settings, cls.setting)
        if choice is False or choice == "pytorch":
            active = "pytorch"
        elif choice is True:
            active = "auto"  # Require an accelerated implementation, regardless of the global setting.
        elif choice != "auto":
            return cls.get_implementation(choice)

        for name in cls.recommended:
            if name not in cls._registered_implementations:
                continue
            # Sparse is built into pytorch, but an explicit "pytorch" still means dense.
            package = name.partition("_")[0]
            if name != "sparse" and package not in CUSTOM_KERNELS_AVAILABLE:
                continue
            if package == "pytorch" and choice is True:
                raise CustomKernelError(f"{cls.setting} requires accelerated {cls.__name__}, but none are available.")
            if active == "auto" or package == active or package == "pytorch":
                return cls.get_implementation(name)

        raise CustomKernelError(f"No implementation of {cls.__name__} is available.")


class MessagePassingKernels(KernelRegistry):
    ops = ("envsum", "sensesum", "featsum")
    setting = "USE_ENV_KERNELS"
    recommended = ("triton", "cupy", "mps_indexmul", "numba", "pytorch_compile", "pytorch_raw")

    def __init__(self, impl_name: str, envsum_impl, sensesum_impl, featsum_impl, wrap=True):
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

        impls = envsum_impl, sensesum_impl, featsum_impl
        if wrap:
            # Registering a custom op twice would replace the original kernels
            # in pytorch before our registry had a chance to reject the name.
            self._check_name(impl_name)
            impls = wrap_envops(impl_name.lower(), *impls)
        super().__init__(impl_name, *impls)


class TensorMessagePassingKernels(KernelRegistry):
    """Implementations of :func:`hippynn.custom_kernels.tensor_env.tensor_env_pytorch.tensor_envsum`."""

    ops = ("tensor_envsum",)
    setting = "USE_TENSOR_ENV_KERNELS"
    recommended = ("triton_indexmul", "triton", "mps_indexmul", "pytorch")


class IndexMulKernels(KernelRegistry):
    """Implementations of :func:`hippynn.custom_kernels.indexed_bilinear.indexmul_pytorch.indexmul`."""

    ops = ("indexmul",)
    setting = "USE_INDEXMUL_KERNELS"
    recommended = ("triton", "mps", "numba", "sparse", "pytorch")


class PolynomialKernels(KernelRegistry):
    """Implementations of :func:`hippynn.custom_kernels.polynomials.polynomials_pytorch.calc_invariants`."""

    ops = ("hop_invariants",)
    setting = "USE_POLYNOMIAL_KERNELS"
    recommended = ("triton_codegen", "triton", "mps", "numba", "pytorch")
