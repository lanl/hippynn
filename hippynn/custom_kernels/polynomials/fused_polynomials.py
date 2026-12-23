"""
Write the HIP-HOP-NN invariants as polynomials with shared intermediate results.

For example, consider the invariant ``"i,ij,jk,k"`` in :mod:`.hop_polynomials`.
With a vector v and a symmetric second order tensor Q, this is::

    y = sum_ijk v[i] * Q[i,j] * Q[j,k] * v[k]

The first two factors give the same vector as the last two, since Q is
symmetric. Instead of expanding the entire sum in the components of v and Q,
we can write::

    u[j] = sum_i v[i] * Q[i,j]
    y    = sum_j u[j] * u[j]

We now have three quadratic polynomials for the components of u and one
polynomial for y in those components. We can also use u in other invariants.

:func:`fused_polynomials` chooses which contractions to compute this way.
It returns a :class:`FusedPolynomials` describing the calculation, not the
values of the invariants. :mod:`.polynomials_codegen` and :mod:`.polynomials_mps`
write the code to evaluate all the polynomials for one point (one feature of
one atom) in a single thread. Each component of u is a local variable, so we don't need a
separate kernel to compute u or an array to store it for all the points.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass

import torch

from .hop_polynomials import _invariant_basis, _pair_polynomials, _pair_size, _repeated_pairs, invariant_polynomial

# A forward component can give rise to four local expressions by double
# backward, so 32 components can mean 128 local values per thread. This is
# a compromise between saving arithmetic and limiting register pressure in
# both precisions, not a guarantee that the compiler won't spill registers.
MAX_INTERMEDIATE_COMPONENTS = 32

# Each key lists the factors in one monomial, in order of increasing variable
# number. For example, {(0, 0, 3): 2.0, (): -1.0} means 2*x0*x0*x3 - 1.
# An empty dictionary is the zero polynomial. There is no padding.
Polynomial = dict[tuple[int, ...], float]


def _polynomial(coefs, terms):
    """Convert one polynomial from the tensors returned by invariant_polynomial."""
    # Like terms have already been collected, so no two keys are the same.
    return dict(zip(map(tuple, terms.tolist()), coefs.tolist(), strict=True))


def _shift_intermediates(polynomial, n_input, offset):
    """Renumber references to intermediates after inserting ``offset`` variables.

    For example, with two inputs, inserting two more inputs changes the term
    ``(0, 2, 2)`` to ``(0, 4, 4)``. Both terms mean x0 times the square of the
    first intermediate. The cutoff ``n_input`` is the *old* number of inputs.
    """
    return {tuple(i if i < n_input else i + offset for i in term): c for term, c in polynomial.items()}


@dataclass
class FusedPolynomials:
    """
    A sequence of assignments followed by a list of results.

    The inputs and intermediates share one numbering scheme. Variable i is
    input column i for ``i < n_input``. Variable ``n_input + i`` is the value
    of ``intermediates[i]``. An intermediate can use the inputs and any
    *earlier* intermediate. Outputs can use all of these variables, but not
    other outputs. Their position in ``outputs`` gives the output column.

    For example, to compute ``u = a*b`` and return ``(u*u, a*u)``, we write::

        FusedPolynomials(
            n_input=2,                  # 0: a, 1: b
            intermediates=[{(0, 1): 1.0}],  # 2: u = a*b
            outputs=[{(2, 2): 1.0}, {(0, 2): 1.0}],
        )

    The two output polynomials use the same variable 2. Neither needs to
    repeat the multiplication of a by b.
    """

    n_input: int
    intermediates: list[Polynomial]
    outputs: list[Polynomial]

    def derivative(self):
        """
        Construct the polynomials for the backwards pass, keeping shared results.

        If the forward calculation gives y as a function of x, the new inputs
        are x followed by the incoming gradients ``g[j] = dL/dy[j]``. The new
        output i is ``dL/dx[i] = sum_j g[j] * dy[j]/dx[i]``. We need one such
        polynomial per input, not a separate polynomial for each entry of the
        Jacobian.

        For the example in :class:`FusedPolynomials`, y is ``(u*u, a*u)``.
        The backwards calculation has four inputs and two intermediates::

            variable    value
                0       a
                1       b
                2       g[0]
                3       g[1]
                4       u     = a*b
                5       dL/du = 2*u*g[0] + a*g[1]

        The outputs are::

            dL/da = u*g[1] + b*(dL/du)
            dL/db =          a*(dL/du)

        Notice that a occurs both directly in the second output of the
        forward calculation and indirectly through u. We add both contributions
        to its gradient. We compute dL/du just once, even though we use it twice.

        The result is another :class:`FusedPolynomials`. Calling ``derivative``
        on it gives the double backwards calculation, with gradients for both
        x and g.
        """
        # Make room for the incoming gradients g between x and the intermediates.
        n_input = self.n_input + len(self.outputs)
        intermediates = [_shift_intermediates(p, self.n_input, len(self.outputs)) for p in self.intermediates]

        # gradients[v][term] is the coefficient of this monomial in dL/dv.
        # We add to it each time we find another use of variable v.
        gradients = defaultdict(lambda: defaultdict(float))

        def propagate(polynomial, grad):
            # grad is the variable NUMBER of the incoming gradient, not its value.
            # Replace each factor in turn by grad. For u*u, the term (4, 4)
            # gives (2, 4) twice in dL/du, hence the coefficient 2 above.
            for term, coef in polynomial.items():
                for i, variable in enumerate(term):
                    product = tuple(sorted((*term[:i], *term[i + 1 :], grad)))
                    gradients[variable][product] += coef

        def gradient(variable):
            return {term: c for term, c in gradients[variable].items() if c}

        # Start at the outputs. The gradient of output j is input self.n_input + j.
        for j, polynomial in enumerate(self.outputs):
            propagate(_shift_intermediates(polynomial, self.n_input, len(self.outputs)), self.n_input + j)

        # Visit just the original intermediates, in reverse order. By the time
        # we reach u, we have seen every use of it, so dL/du is complete.
        # Append its polynomial and pass its new variable number to propagate,
        # just as we passed the number of g[j] for output j.
        for i in reversed(range(len(intermediates))):
            grad = gradient(n_input + i)
            if grad:
                intermediates.append(grad)
                propagate(intermediates[i], n_input + len(intermediates) - 1)

        return FusedPolynomials(n_input, intermediates, [gradient(i) for i in range(self.n_input)])


def horner_expression(polynomial):
    """
    Writes a polynomial in Horner form, using x0, x1, etc. for the inputs.
    For example, we would write ``x0 * x1 + x0 * x2`` as ``x0 * (x1 + x2)``.
    We factor out the variable common to the most monomials, then repeat this
    procedure for the polynomial in parentheses and for the remaining terms.

    The result is valid both in python and in the Metal shading language.

    :param polynomial: dictionary mapping tuples of variable indices to coefficients
    :return: expression for the polynomial as a string
    """
    # The empty tuple denotes the constant term. There is nothing to factor out of it.
    remaining = polynomial.copy()
    constant = remaining.pop((), 0.0)
    summands = []

    while remaining:
        # Count each variable only once per monomial, even in e.g. x0 * x0 * x1.
        counts = Counter(index for monomial in remaining for index in set(monomial))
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


def fused_polynomials(l_max, n_max, bases):
    """
    Construct the HIP-HOP-NN invariants, factoring out repeated contractions.

    We start with each invariant expanded in the original inputs. To find a
    shorter expression, we look at pairs of tensors in the *einsum indices*,
    not pairs of variables in the expanded polynomial. We replace repeated
    contractions by a new tensor and expand the invariant again, this time
    treating the components of the new tensor as additional inputs.

    For example, with ``l_max=2`` and ``n_max=4``, the invariant ``"i,ij,jk,k"``
    has 18 monomials. The three components of u in the example at the top of
    this module have 3, 3 and 4 monomials, respectively. The invariant itself
    now needs just 3 more, one square per component. We save 18 - 10 - 3 = 5
    monomials. The nine original inputs are numbered 0 through 8, so the new
    output polynomial is ``{(9, 9): 1.0, (10, 10): 1.0, (11, 11): 1.0}``.

    At each step we choose the contraction that saves the most monomials
    and fits in the remaining space for intermediate components. This is an
    estimate of the work saved, not a count of instructions in the generated
    kernel. For example, the code generator can still factor each polynomial
    separately using Horner's rule.

    :param l_max: maximum tensor order
    :param n_max: maximum number of tensors multiplied together in an invariant
    :param bases: dictionary giving the Cartesian basis for each order through l_max
    :return: a :class:`FusedPolynomials` with the same output order as :func:`.hop_polynomials.hop_polynomials`
    """
    with torch.device("cpu"):
        invariants, bases = _invariant_basis(l_max, n_max, bases)
        n_input = (l_max + 1) ** 2
        outputs = [_polynomial(*invariant_polynomial(s, bases)) for s in invariants]

        # A pair (p, q, k) contracts k indices of tensors of orders p and q.
        # In the example above, "i,ij,jk,k" is output 5, so we have
        # users[(1, 2, 1)][5] = [(0, 1), (3, 2)]. These are factor positions:
        # contract v[i] with Q[i,j] and v[k] with Q[j,k]. We need at least
        # two such uses in one invariant, with no factor used twice.
        users = defaultdict(dict)
        for i, invariant in enumerate(invariants):
            for pair, uses in _repeated_pairs(invariant.split(",")).items():
                if _pair_size(pair) <= MAX_INTERMEDIATE_COMPONENTS:
                    users[pair][i] = uses

        # For each candidate we need both sides of the substitution:
        #  * components: how to compute the new tensor from the original inputs.
        #  * replacements[i]: how to compute output i using the new tensor.
        # The basis expresses Cartesian entries of the tensor in terms of its
        # independent components. Temporarily number them starting at n_input,
        # as if this were the only candidate we were going to use.
        candidates = {}
        for pair, uses_by_output in users.items():
            components, basis = _pair_polynomials(pair, bases)
            replacements = {}
            for i, uses in uses_by_output.items():
                replacements[i] = _polynomial(*invariant_polynomial(invariants[i], bases, uses, (basis, n_input)))
            candidates[pair] = [_polynomial(*p) for p in components], replacements

        intermediates = []
        claimed = set()
        while candidates:
            # Each replacement was built from the original invariant, not from
            # a previous replacement. Once we choose one, mark that output as
            # claimed. Recompute the savings for the remaining outputs, charging
            # only once for the components shared by all of them.
            best_score = 0
            for pair, (components, replacements) in candidates.items():
                if len(intermediates) + len(components) > MAX_INTERMEDIATE_COMPONENTS:
                    continue
                savings = sum(len(outputs[i]) - len(p) for i, p in replacements.items() if i not in claimed)
                score = savings - sum(map(len, components))
                if score > best_score:
                    best_pair, best_score = pair, score
            if not best_score:
                break

            # The new components follow the ones we have already chosen. Only
            # the replacements refer to them, so only those need renumbering.
            components, replacements = candidates.pop(best_pair)
            for i, polynomial in replacements.items():
                if i not in claimed:
                    outputs[i] = _shift_intermediates(polynomial, n_input, len(intermediates))
                    claimed.add(i)
            intermediates.extend(components)

        return FusedPolynomials(n_input, intermediates, outputs)
