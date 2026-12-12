"""
Compile a polynomial table into a straight-line Gluon kernel.

The gather kernels interpret the coefficients and terms at runtime: every factor
of every monomial costs a load of its index and a load of the input it names. Here
the table is turned into source code once, so each factor is a register operand
and each coefficient is a literal in the instruction stream.

Each polynomial has its own section: a barrier, loads of the inputs it uses, and
the polynomial in nested Horner form stored straight to the output. Without the
barrier the compiler hoists loads to the top of the kernel. For large derivative
tables more inputs stay live than a thread has registers and they spill to local
memory. With one warp per block the barrier has no other warp to wait for.

Gluon states the memory layout explicitly (one point per thread). Inferring a
layout for every load and store in triton is expensive for higher derivatives.
The same generator handles the original table and every derivative table from
:func:`~hippynn.custom_kernels.polynomials.hop_polynomials.polynomial_derivative`.
"""
from functools import cache
import collections
import hashlib
import linecache

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


def table_to_polynomials(coefs, terms, polynomial_sizes):
    """
    Read a polynomial table into one ``{monomial: coefficient}`` dictionary per polynomial.

    A monomial is a sorted tuple of input indices, with repeats for powers, so ``(0, 0, 3)`` means
    x0*x0*x3. Padding entries (-1) are dropped, repeated monomials are summed, and zero coefficients
    are removed.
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
    Write ``polynomial`` as a nested Horner expression over inputs named ``x{i}``.

    Repeatedly takes the input x_v appearing in the most remaining monomials and factors it out of
    them, giving p = x_v * q_v + x_w * q_w + ... + c, with each quotient q written the same way.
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
    """Print a Gluon kernel that evaluates every polynomial, one fenced section each."""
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
    # Triton would otherwise compile a separate copy for each stride and size that is 1 or divisible
    # by 16, i.e. a new compile for many batch shapes; one point per thread gains nothing from that.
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
    Define the Gluon function in ``source``.

    The source is registered with linecache so that Gluon (which reads a function's source to compile
    it) and tracebacks can see it. The file name includes a hash of the source, so distinct kernels
    with the same name do not collide.
    """
    filename = f"<generated {name} {hashlib.sha1(source.encode()).hexdigest()[:12]}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = {"gluon": gluon, "gl": gl}
    exec(compile(source, filename, "exec"), namespace)
    return namespace[name]


@cache
def generated_kernel(coefs, terms, sizes):
    """Compile once for each table in the polynomial cache, independent of batch size."""
    name = "evaluate_hop_polynomials"
    return compile_kernel(name, kernel_source(name, table_to_polynomials(coefs, terms, sizes)))


def concatenate(x, grad_output):
    """Keep adjacent points contiguous in the derivative input, with a single copy."""
    return torch.cat([x.t(), grad_output.t()]).t()


def evaluate_polynomials(x, coefs, terms, sizes):
    """Adjacent threads process adjacent points, so store each output column contiguously."""
    n_points = x.shape[0]
    output = x.new_empty((len(sizes), n_points)).t()
    kernel = generated_kernel(coefs, terms, sizes)
    kernel[(triton.cdiv(n_points, 32),)](
        x, output, *x.stride(), *output.stride(), n_points, BLOCK=32, num_warps=1, num_stages=1,
    )
    return output
