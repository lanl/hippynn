"""
Gluon implementation of the polynomial kernels for HIP-HOP-NN.

In the other triton implementations we look up the indices for each monomial
and then use these indices to look up the components of the tensor features.
Since we know the polynomials ahead of time, we can instead write out the
multiplications and additions explicitly, including the coefficients in the
code. We do this once for the invariants and again for each backwards pass
using the polynomials from :func:`~hippynn.custom_kernels.polynomials.hop_polynomials.polynomial_derivative`.

For each polynomial we load the inputs we need, evaluate the polynomial in
Horner form and store the result. Why put a barrier before each polynomial?
Without it we found that the compiler moved loads up to the beginning of the
kernel. Particularly for the derivatives we then needed more registers than
were available and some of the inputs had to be stored in local memory. Since
we only use one warp per block there are no other warps to wait for.

Using Gluon we specify the layout explicitly, with one point (one feature of
one atom) per thread. Having triton infer a layout for each load and store
can take quite a while for the higher derivatives.
"""

from functools import cache
import collections
import hashlib
import linecache

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from ..registry import PolynomialKernels
from .autograd_wrapper import get_polynomial_levels, wrap_polynomials

try:
    from .polynomials_numba import hop_invariants as hop_invariants_alternative
except ImportError:
    from .polynomials_pytorch import calc_invariants as hop_invariants_alternative

PYTORCH_L_MAX = 1  #: For l_max at or below this value there are so few invariants that pytorch is faster.


def table_to_polynomials(coefs, terms, polynomial_sizes):
    """
    Converts the coefficients and indices to a list of dictionaries, one for each
    polynomial. For example, the key ``(0, 0, 3)`` gives the coefficient of
    ``x[0] * x[0] * x[3]``. We omit the padding (-1), sort the indices and add
    up like terms, dropping any terms with zero coefficient.

    :param coefs: (n_monomials,) floating point tensor of coefficients
    :param terms: (n_monomials, degree) index tensor indicating the factors in each monomial
    :param polynomial_sizes: (n_polynomials,) number of monomials in each polynomial
    :return: list of dictionaries mapping monomials to coefficients
    """
    coefs, terms, polynomial_sizes = coefs.tolist(), terms.tolist(), polynomial_sizes.tolist()
    polynomials = []
    monomial_index = 0
    for size in polynomial_sizes:
        polynomial = collections.defaultdict(float)
        for _ in range(size):
            monomial = tuple(sorted(term for term in terms[monomial_index] if term >= 0))
            polynomial[monomial] += coefs[monomial_index]
            monomial_index += 1
        polynomials.append({monomial: c for monomial, c in polynomial.items() if c != 0.0})
    return polynomials


def horner_expression(polynomial):
    """
    Writes a polynomial in Horner form, using x0, x1, etc. for the inputs.
    For example, we would write ``x0 * x1 + x0 * x2`` as ``x0 * (x1 + x2)``.
    We factor out the variable common to the most monomials, then repeat this
    procedure for the polynomial in parentheses and for the remaining terms.

    :param polynomial: dictionary of coefficients as returned by :func:`table_to_polynomials`
    :return: python expression for the polynomial as a string
    """
    remaining = {monomial: c for monomial, c in polynomial.items() if monomial}
    terms = []
    while remaining:
        monomials_containing = collections.Counter(v for monomial in remaining for v in set(monomial))
        v, _ = monomials_containing.most_common(1)[0]
        quotient = {}
        for monomial in [monomial for monomial in remaining if v in monomial]:
            reduced = list(monomial)
            reduced.remove(v)
            quotient[tuple(reduced)] = remaining.pop(monomial)
        q = horner_expression(quotient)
        if q == "1.0":
            terms.append(f"x{v}")
        elif " + " in q:
            terms.append(f"x{v} * ({q})")
        else:
            terms.append(f"x{v} * {q}")
    constant = polynomial.get((), 0.0)
    if constant != 0.0 or not terms:
        terms.append(repr(constant))
    return " + ".join(terms)


UNSPECIALIZED_ARGUMENTS = ("x_row_stride", "x_col_stride", "output_row_stride", "output_col_stride", "num_points")


def kernel_source(name, polynomials):
    """Returns the source for a Gluon kernel evaluating all of the polynomials."""
    # Triton 3.9 renamed thread_barrier to barrier.
    barrier = "gl.barrier()" if hasattr(gl, "barrier") else "gl.thread_barrier()"
    sections = []
    for index, polynomial in enumerate(polynomials):
        inputs = sorted({v for monomial in polynomial for v in monomial})
        value = horner_expression(polynomial)
        if not inputs:
            value = f"gl.full([BLOCK], {value}, output_ptr.dtype.element_ty, layout)"
        lines = [f"# polynomial {index}", barrier]
        lines += [f"x{i} = gl.load(x_row_ptr + {i} * x_col_stride, mask=mask, other=0.0)" for i in inputs]
        lines.append(f"gl.store(output_row_ptr + {index} * output_col_stride, {value}, mask=mask)")
        sections.append("\n    ".join(lines))
    body = "\n\n    ".join(sections)
    # Otherwise triton distinguishes sizes and strides equal to 1 or divisible
    # by 16. We don't gain anything by recompiling for these cases since each
    # thread only evaluates the polynomials at one point.
    return f'''@gluon.jit(do_not_specialize=[{", ".join(repr(arg) for arg in UNSPECIALIZED_ARGUMENTS)}])
def {name}(x_ptr, output_ptr, x_row_stride, x_col_stride, output_row_stride, output_col_stride, num_points,
        BLOCK: gl.constexpr):
    """Evaluates {len(polynomials)} polynomials, one point per thread."""
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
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


@cache
def generated_kernel(coefs, terms, sizes):
    """Generates the Gluon function once per set of polynomials, regardless of batch size."""
    name = "evaluate_hop_polynomials"
    return compile_kernel(name, kernel_source(name, table_to_polynomials(coefs, terms, sizes)))


def evaluate_polynomials(x, coefs, terms, sizes):
    """Evaluates the polynomials at each point using the generated kernel."""
    # Consecutive threads work on consecutive points, so we want the points
    # rather than the polynomials to be contiguous in the output.
    n_points = x.shape[0]
    output = x.new_empty((len(sizes), n_points)).t()
    kernel = generated_kernel(coefs, terms, sizes)
    kernel[(triton.cdiv(n_points, 32),)](
        x,
        output,
        *x.stride(),
        *output.stride(),
        n_points,
        BLOCK=32,
        num_warps=1,
        num_stages=1,
    )
    return output


_codegen = wrap_polynomials(evaluate_polynomials)


def hop_invariants(l_max, n_max, tensor_features, C):
    if tensor_features.device.type == "cpu" or tensor_features.shape[0] == 0 or l_max <= PYTORCH_L_MAX:
        return hop_invariants_alternative(l_max, n_max, tensor_features, C)
    levels = get_polynomial_levels(l_max, n_max, tensor_features, C)
    return _codegen(tensor_features, levels, 0)


triton_codegen_polynomial_kernels = PolynomialKernels("triton_codegen", hop_invariants)
