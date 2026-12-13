"""HIP-HOP polynomials with shared intermediate expressions for code generation."""

from collections import defaultdict
from dataclasses import dataclass

import torch

from .hop_polynomials import _invariant_basis, _pair_polynomials, _pair_size, _repeated_pairs, invariant_polynomial

# A forward component can give rise to four local expressions by double
# backward, so 32 components can mean 128 local values per thread. This is
# a compromise between saving arithmetic and limiting register pressure in
# both precisions, not a guarantee that the compiler won't spill registers.
MAX_INTERMEDIATE_COMPONENTS = 32

# For example, {(0, 0, 3): 2.0} represents 2 * x[0] * x[0] * x[3].
Polynomial = dict[tuple[int, ...], float]


def _polynomial(coefs, terms):
    # invariant_polynomial and _pair_polynomials already give us sorted
    # monomials with like terms collected, before padding for table lookup.
    return dict(zip(map(tuple, terms.tolist()), coefs.tolist(), strict=True))


def _shift_intermediates(polynomial, n_input, offset):
    """Move the intermediate columns, leaving the original inputs in place."""
    return {tuple(i if i < n_input else i + offset for i in term): c for term, c in polynomial.items()}


@dataclass
class FusedPolynomials:
    """Evaluate the intermediates in order, followed by the output polynomials.

    Variables 0 through n_input-1 are the input columns. Variable n_input+i
    is the result of intermediates[i], usable by all subsequent expressions.
    """

    n_input: int
    intermediates: list[Polynomial]
    outputs: list[Polynomial]

    def derivative(self):
        """Return the polynomials for the backwards pass, now in the inputs (x, g)."""
        # Make room for the incoming gradients g between x and the intermediates.
        n_input = self.n_input + len(self.outputs)
        intermediates = [_shift_intermediates(p, self.n_input, len(self.outputs)) for p in self.intermediates]
        gradients = defaultdict(lambda: defaultdict(float))

        def propagate(polynomial, grad):
            # Each occurrence of a variable contributes the product of the
            # remaining factors times the gradient of this polynomial.
            for term, coef in polynomial.items():
                for i, variable in enumerate(term):
                    product = tuple(sorted((*term[:i], *term[i + 1 :], grad)))
                    gradients[variable][product] += coef

        def gradient(variable):
            return {term: c for term, c in gradients[variable].items() if c}

        for j, polynomial in enumerate(self.outputs):
            propagate(_shift_intermediates(polynomial, self.n_input, len(self.outputs)), self.n_input + j)

        # In reverse order we have seen all uses of u by the time we reach
        # its definition. Compute dL/du once and name it, rather than expanding
        # its entire polynomial into every product (dL/du) * (du/dx).
        for i in reversed(range(len(intermediates))):
            grad = gradient(n_input + i)
            if grad:
                intermediates.append(grad)
                propagate(intermediates[i], n_input + len(intermediates) - 1)

        return FusedPolynomials(n_input, intermediates, [gradient(i) for i in range(self.n_input)])


def fused_polynomials(l_max, n_max, bases):
    """Greedily factor repeated tensor pairs by the net number of monomials saved."""
    with torch.device("cpu"):
        invariants, bases = _invariant_basis(l_max, n_max, bases)
        n_input = (l_max + 1) ** 2
        outputs = [_polynomial(*invariant_polynomial(s, bases)) for s in invariants]

        # Try each contraction with at least two disjoint uses. For scoring,
        # number its components starting at n_input; assign final columns below.
        users = defaultdict(dict)
        for i, invariant in enumerate(invariants):
            for pair, uses in _repeated_pairs(invariant.split(",")).items():
                if _pair_size(pair) <= MAX_INTERMEDIATE_COMPONENTS:
                    users[pair][i] = uses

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
            # Charge for computing each component only once, even when multiple
            # invariants can use it. Don't replace the same invariant twice.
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

            components, replacements = candidates.pop(best_pair)
            for i, polynomial in replacements.items():
                if i not in claimed:
                    outputs[i] = _shift_intermediates(polynomial, n_input, len(intermediates))
                    claimed.add(i)
            intermediates.extend(components)

        return FusedPolynomials(n_input, intermediates, outputs)
