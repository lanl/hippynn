import warnings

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

    def register(self, impl_name: str):
        impl_name = impl_name.lower()
        if impl_name in self._registered_implementations:
            raise ValueError(f"Already have implementation of kernels named {impl_name}!")
        else:
            self._registered_implementations[impl_name] = self

    @classmethod
    def get_implementation(cls, impl_name):
        """Look up an implementation by its exact name, irrespective of the kernel settings."""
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
        if choice is False:
            return cls.get_implementation("pytorch")
        if choice is True:
            active = "auto"  # Require an accelerated implementation, regardless of the global setting.
        elif choice != "auto":
            return cls.get_implementation(choice)
        elif active != "auto" and active not in CUSTOM_KERNELS_AVAILABLE:
            # A specific implementation such as "sparse" rather than a package name.
            return cls.get_implementation(active if active in cls._registered_implementations else "pytorch")

        for name in cls.recommended:
            # For example, both triton_codegen and triton use the triton package.
            package = name.partition("_")[0]
            if package not in CUSTOM_KERNELS_AVAILABLE or name not in cls._registered_implementations:
                continue
            if name == "pytorch" and choice is True:
                raise CustomKernelError(f"{cls.setting} requires accelerated {cls.__name__}, but none are available.")
            if active == "auto" or package == active or name == "pytorch":
                return cls.get_implementation(name)

        raise CustomKernelError(f"No implementation of {cls.__name__} is available.")


class MessagePassingKernels(KernelRegistry):
    ops = ("envsum", "sensesum", "featsum")
    setting = "USE_ENV_KERNELS"
    recommended = ("triton", "numba", "cupy", "pytorch")

    def __new__(cls, impl_name: str, envsum_impl, sensesum_impl, featsum_impl, wrap=True, compiler=None):
        """
        __new__ is specialized so handle the case where compilation errors.
        """
        if compiler is not None:
            try:
                envsum_impl, sensesum_impl, featsum_impl = map(compiler, (envsum_impl, sensesum_impl, featsum_impl))
            except Exception as e:
                w = RuntimeWarning(*e.args)
                w.with_traceback(e.__traceback__)
                warnings.warn(w)
                warnings.warn(f"Compilation errored, custom kernel implementation '{impl_name}' will not be available.")
                return None
        return super().__new__(cls)

    def __init__(
        self,
        impl_name: str,
        envsum_impl,
        sensesum_impl,
        featsum_impl,
        wrap=True,
        compiler=None,
    ):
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
    recommended = ("triton", "pytorch")


class IndexMulKernels(KernelRegistry):
    """Implementations of :func:`hippynn.custom_kernels.indexed_bilinear.indexmul_pytorch.indexmul`."""

    ops = ("indexmul",)
    setting = "USE_INDEXMUL_KERNELS"
    recommended = ("triton", "numba", "pytorch")


class PolynomialKernels(KernelRegistry):
    """Implementations of :func:`hippynn.custom_kernels.polynomials.polynomials_pytorch.calc_invariants`."""

    ops = ("hop_invariants",)
    setting = "USE_POLYNOMIAL_KERNELS"
    recommended = ("triton_codegen", "triton", "numba", "pytorch")
