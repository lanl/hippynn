"""
Metal implementation of the polynomial kernels for HIP-HOP-NN on Apple GPUs.

As in :mod:`~hippynn.custom_kernels.polynomials.polynomials_codegen`, we write
out the multiplications and additions for each set of polynomials, including
the coefficients, and compile the result with ``torch.mps.compile_shader``.
We do this once for the invariants and again for each backwards pass, using
:mod:`~hippynn.custom_kernels.polynomials.fused_polynomials` to share
intermediate expressions between the polynomials.

Each thread evaluates all of the polynomials at one point, i.e. for one
feature of one atom. For example, given the monomials ``x0*x1`` and ``x0*x2``,
we generate::

    const float x0 = float(x_row[0 * x_col_stride]);
    const float x1 = float(x_row[1 * x_col_stride]);
    const float x2 = float(x_row[2 * x_col_stride]);
    output_row[0 * output_col_stride] = T(x0 * (x1 + x2));

An intermediate is another local variable rather than a store to memory.
Metal compiles even the double backwards pass for ``l_max=3`` in a fraction
of a second, so unlike Gluon we don't need to spell out a layout. Metal has
no double precision. We support single and half precision and bfloat16,
computing in single precision.
"""

import torch

from .. import polynomials
from ..registry import PolynomialKernels
from .autograd_wrapper import PolynomialLevels, wrap_polynomial_evaluation
from .fused_polynomials import FusedPolynomials, fused_polynomials, horner_expression

try:
    from .polynomials_numba import hop_invariants as hop_invariants_alternative
except ImportError:
    from .polynomials_pytorch import calc_invariants as hop_invariants_alternative

_GENERATED_LEVELS = {}

_MAX_POINTS = 2**31  # Points per launch, within the 32-bit grid.

_VALUE_TYPES = {torch.float32: "float", torch.float16: "half", torch.bfloat16: "bfloat"}


def kernel_source(program):
    """Return the Metal source for one forward or derivative calculation, for each type of value."""
    lines = []

    def expression(polynomial):
        variables = {i for term in polynomial for i in term}
        for column in sorted(variables - loaded):
            if column < program.n_input:  # Higher indices are already defined by local assignments.
                lines.append(f"const float x{column} = float(x_row[{column} * x_col_stride]);")
                loaded.add(column)
        return horner_expression(polynomial)

    # Each variable can be declared only once, so we load each column at first
    # use and share it with all later polynomials. It is up to the compiler
    # how long to keep it in a register.
    loaded = set()
    for i, polynomial in enumerate(program.intermediates):
        value = expression(polynomial)
        lines.append(f"const float x{program.n_input + i} = {value};")

    for i, polynomial in enumerate(program.outputs):
        lines.extend(["", f"// polynomial {i}"])
        value = expression(polynomial)
        lines.append(f"output_row[{i} * output_col_stride] = T({value});")

    body = "\n    ".join(lines)
    return f"""
#include <metal_stdlib>
using namespace metal;

// Evaluates {len(program.outputs)} polynomials, one point per thread.
template <typename T>
kernel void evaluate_hop_polynomials(
    device const T* x,
    device T* output,
    constant long* strides,  // Rows and columns of x, then of the output.
    constant long& num_points,
    uint point [[thread_position_in_grid]]) {{
    if (point >= num_points) return;
    device const T* x_row = x + point * strides[0];
    device T* output_row = output + point * strides[2];
    const long x_col_stride = strides[1];
    const long output_col_stride = strides[3];

    {body}
}}

{_instantiations()}
"""


def _instantiations():
    """Explicit instantiations of the kernel for each floating point type."""
    lines = []
    for value in _VALUE_TYPES.values():
        signature = f"device const {value}*, device {value}*, constant long*, constant long&, uint"
        if value == "bfloat":
            lines.append("#if __METAL_VERSION__ >= 310  // bfloat requires Metal 3.1.")
        name = f"evaluate_hop_polynomials_{value}"
        lines.append(f'template [[host_name("{name}")]] kernel void evaluate_hop_polynomials<{value}>({signature});')
        if value == "bfloat":
            lines.append("#endif")
    return "\n".join(lines)


def generate_level(program):
    """Keep the expressions for differentiation alongside the compiled Metal library."""
    return program, torch.mps.compile_shader(kernel_source(program))


def evaluate_polynomials(x, level):
    """Evaluate the polynomials at each point using the generated kernel."""
    program, library = level
    if x.ndim != 2 or x.shape[1] != program.n_input:
        raise ValueError(f"Expected a matrix with {program.n_input} input columns.")
    # Consecutive threads work on consecutive points, so we want the points
    # rather than the polynomials to be contiguous in the output.
    n_points = x.shape[0]
    output = x.new_empty((len(program.outputs), n_points)).t()
    kernel = getattr(library, f"evaluate_hop_polynomials_{_VALUE_TYPES[x.dtype]}")
    strides = [*x.stride(), *output.stride()]
    # The kernel sees each slice starting from its own first point.
    for start in range(0, n_points, _MAX_POINTS):
        count = min(_MAX_POINTS, n_points - start)
        kernel(x[start:], output[start:], strides, count, threads=count)
    return output


_codegen = wrap_polynomial_evaluation(
    "mps", evaluate_polynomials, lambda level: generate_level(level[0].derivative()), device="mps", points_contiguous=True
)

# Compile a trivial polynomial when the module is imported, both to find out
# which types this version of Metal supports and so that any errors go
# through the usual import warning.
if torch.backends.mps.is_available():
    _, _library = generate_level(FusedPolynomials(n_input=1, intermediates=[], outputs=[{(0,): 1.0}]))
    _SUPPORTED = {dtype for dtype, value in _VALUE_TYPES.items() if hasattr(_library, f"evaluate_hop_polynomials_{value}")}
else:
    _SUPPORTED = set()


def hop_invariants(l_max, n_max, tensor_features, C):
    unsupported = tensor_features.device.type != "mps" or tensor_features.dtype not in _SUPPORTED
    if unsupported or tensor_features.shape[0] == 0 or l_max <= polynomials.PYTORCH_L_MAX:
        return hop_invariants_alternative(l_max, n_max, tensor_features, C)

    # These levels contain only Python expressions and Metal libraries, not
    # device tensors. Each library has a kernel for each type of value.
    key = l_max, n_max
    if key not in _GENERATED_LEVELS:
        program = fused_polynomials(l_max, n_max, dict(enumerate(C)))
        _GENERATED_LEVELS[key] = PolynomialLevels(generate_level(program), len(program.outputs))

    # Save point-contiguous inputs for the backwards passes. The extra copy
    # need not pay for itself if we only evaluate the invariants once.
    if torch.is_grad_enabled() and tensor_features.requires_grad:
        tensor_features = tensor_features.t().contiguous().t()
    return _codegen(tensor_features, _GENERATED_LEVELS[key])


mps_polynomial_kernels = PolynomialKernels("mps", hop_invariants)
