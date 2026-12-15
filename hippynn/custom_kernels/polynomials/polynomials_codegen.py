"""
Gluon implementation of the polynomial kernels for HIP-HOP-NN.

In the other triton implementations we look up the indices for each monomial
and then use these indices to look up the components of the tensor features.
Since we know the polynomials ahead of time, we can instead write out the
multiplications and additions explicitly, including the coefficients in the
code. We do this once for the invariants and again for each backwards pass
using :mod:`~hippynn.custom_kernels.polynomials.fused_polynomials` to share
intermediate expressions between the polynomials.

Each thread evaluates all of the polynomials at one point, i.e. for one
feature of one atom. We use Gluon to specify this layout explicitly, since
having triton infer a layout for each load and store can take quite a while
for the higher derivatives.

For example, given the monomials ``x0*x1`` and ``x0*x2``, we generate code to load
columns 0, 1 and 2, compute ``x0 * (x1 + x2)``, and store one column of the
output. For an intermediate we simply assign the result to another variable
instead of storing it to memory.
"""

import collections
import hashlib
import linecache

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from ..registry import PolynomialKernels
from .autograd_wrapper import PolynomialLevels, wrap_polynomial_evaluation
from .fused_polynomials import fused_polynomials

try:
    from .polynomials_numba import hop_invariants as hop_invariants_alternative
except ImportError:
    from .polynomials_pytorch import calc_invariants as hop_invariants_alternative

PYTORCH_L_MAX = 1  #: For l_max at or below this value there are so few invariants that pytorch is faster.


_GENERATED_LEVELS = {}


def horner_expression(polynomial):
    """
    Writes a polynomial in Horner form, using x0, x1, etc. for the inputs.
    For example, we would write ``x0 * x1 + x0 * x2`` as ``x0 * (x1 + x2)``.
    We factor out the variable common to the most monomials, then repeat this
    procedure for the polynomial in parentheses and for the remaining terms.

    :param polynomial: dictionary mapping tuples of variable indices to coefficients
    :return: python expression for the polynomial as a string
    """
    # The empty tuple denotes the constant term. There is nothing to factor out of it.
    remaining = polynomial.copy()
    constant = remaining.pop((), 0.0)
    summands = []

    while remaining:
        # Count each variable only once per monomial, even in e.g. x0 * x0 * x1.
        counts = collections.Counter(index for monomial in remaining for index in set(monomial))
        variable, _ = counts.most_common(1)[0]

        # Write the remaining polynomial as x[variable] * quotient + remainder.
        # Remove just one factor from each of the monomials in the first part.
        divisible = [monomial for monomial in remaining if variable in monomial]
        quotient = {}
        for monomial in divisible:
            factors = list(monomial)
            factors.remove(variable)
            quotient[tuple(factors)] = remaining.pop(monomial)

        expression = horner_expression(quotient)
        if expression == "1.0":
            summands.append(f"x{variable}")
        elif " + " in expression:
            summands.append(f"x{variable} * ({expression})")
        else:
            summands.append(f"x{variable} * {expression}")

    if constant != 0.0 or not summands:
        summands.append(repr(constant))
    return " + ".join(summands)


UNSPECIALIZED_ARGUMENTS = ("x_row_stride", "x_col_stride", "output_row_stride", "output_col_stride", "num_points")


def kernel_source(name, program):
    """Return the Gluon source for one forward or derivative calculation."""
    # Triton 3.9 renamed thread_barrier to barrier.
    barrier = "gl.barrier()" if hasattr(gl, "barrier") else "gl.thread_barrier()"
    lines = []

    def expression(polynomial, loaded):
        variables = {i for term in polynomial for i in term}
        for column in sorted(variables - loaded):
            if column < program.n_input:  # Higher indices are already defined by local assignments.
                lines.append(f"x{column} = gl.load(x_row_ptr + {column} * x_col_stride, mask=mask, other=0.0)")
                loaded.add(column)

        result = horner_expression(polynomial)
        if not variables:
            # Even a constant (e.g. a zero derivative) needs one value per point.
            result = f"gl.full([BLOCK], {result}, output_ptr.dtype.element_ty, layout)"
        return result

    # Many components of a tensor contraction use the same inputs. Load each
    # column at first use and share it across the whole group. Repeating these
    # loads with barriers between them can prevent triton from combining them.
    loaded = set()
    for i, polynomial in enumerate(program.intermediates):
        value = expression(polynomial, loaded)
        lines.append(f"x{program.n_input + i} = {value}")

    for i, polynomial in enumerate(program.outputs):
        # Give each output its own loads. In some compiler versions triton
        # hoisted loads for many outputs to the start of the kernel, keeping
        # enough inputs live to cause register spills in the backwards passes.
        # The barrier discourages this; we don't need it for synchronization.
        lines.extend(["", f"# polynomial {i}", barrier])
        value = expression(polynomial, set())
        lines.append(f"gl.store(output_row_ptr + {i} * output_col_stride, {value}, mask=mask)")

    body = "\n    ".join(lines)

    # Otherwise triton distinguishes sizes and strides equal to 1 or divisible
    # by 16. We don't gain anything by recompiling for these cases since each
    # thread only evaluates the polynomials at one point.
    return f'''@gluon.jit(do_not_specialize={list(UNSPECIALIZED_ARGUMENTS)!r})
def {name}(x_ptr, output_ptr, x_row_stride, x_col_stride, output_row_stride, output_col_stride, num_points,
        BLOCK: gl.constexpr):
    """Evaluates {len(program.outputs)} polynomials, one point per thread."""
    layout: gl.constexpr = gl.BlockedLayout([1], [BLOCK], [gl.num_warps()], [0])
    rows = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = rows < num_points
    rows = rows.to(gl.int64)
    x_col_stride = x_col_stride.to(gl.int64)
    output_col_stride = output_col_stride.to(gl.int64)
    x_row_ptr = x_ptr + rows * x_row_stride
    output_row_ptr = output_ptr + rows * output_row_stride

    {body}
'''


def compile_kernel(name, source):
    """
    Defines the Gluon function given by ``source``.

    Note that Gluon needs to read the python source of the function in order
    to compile it. Since we haven't written a file, we put the source in
    linecache ourselves. This also lets us see the code in tracebacks. We
    include a hash in the file name since different sets of polynomials give
    us different functions with the same name.
    """
    filename = f"<generated {name} {hashlib.sha1(source.encode()).hexdigest()[:12]}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = {"gluon": gluon, "gl": gl}
    exec(compile(source, filename, "exec"), namespace)
    return namespace[name]


def generate_level(program):
    """Keep the expressions for differentiation alongside the generated Gluon function."""
    name = "evaluate_hop_polynomials"
    return program, compile_kernel(name, kernel_source(name, program))


def evaluate_polynomials(x, level):
    """Evaluate the polynomials at each point using the generated kernel."""
    program, kernel = level
    if x.ndim != 2 or x.shape[1] != program.n_input:
        raise ValueError(f"Expected a matrix with {program.n_input} input columns.")
    # Consecutive threads work on consecutive points, so we want the points
    # rather than the polynomials to be contiguous in the output.
    n_points = x.shape[0]
    output = x.new_empty((len(program.outputs), n_points)).t()
    block = torch.cuda.get_device_properties(x.device).warp_size
    kernel[(triton.cdiv(n_points, block),)](
        x,
        output,
        *x.stride(),
        *output.stride(),
        n_points,
        BLOCK=block,
        num_warps=1,
        num_stages=1,
    )
    return output


_codegen = wrap_polynomial_evaluation(
    "triton_codegen", evaluate_polynomials, lambda level: generate_level(level[0].derivative()), device="cuda", points_contiguous=True
)


def hop_invariants(l_max, n_max, tensor_features, C):
    if tensor_features.device.type == "cpu" or tensor_features.shape[0] == 0 or l_max <= PYTORCH_L_MAX:
        return hop_invariants_alternative(l_max, n_max, tensor_features, C)

    # These levels contain only Python expressions and JIT functions, not
    # device tensors. Gluon specializes the same function for each dtype.
    key = l_max, n_max
    if key not in _GENERATED_LEVELS:
        program = fused_polynomials(l_max, n_max, dict(enumerate(C)))
        _GENERATED_LEVELS[key] = PolynomialLevels(generate_level(program), len(program.outputs))

    # Save point-contiguous inputs for the backwards passes. The extra copy
    # need not pay for itself if we only evaluate the invariants once.
    if torch.is_grad_enabled() and tensor_features.requires_grad:
        tensor_features = tensor_features.t().contiguous().t()
    return _codegen(tensor_features, _GENERATED_LEVELS[key])


triton_codegen_polynomial_kernels = PolynomialKernels("triton_codegen", hop_invariants)
