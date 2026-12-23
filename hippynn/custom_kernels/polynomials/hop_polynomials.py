"""
Computes the coefficients of the HIP-HOP-NN invariants as polynomials in the
components of the tensor features.

We store the monomials of each polynomial consecutively. For example, for
``2 * x[0] * x[1] + x[2]`` we have two monomials with coefficients 2 and 1.
Their indices are ``[0, 1]`` and ``[2, -1]``, respectively. The -1 just indicates
that there is no second factor in the second monomial.

We use the following notation for a set of polynomials:

* coefs (n_monomials,) floating point tensor of coefficients
* terms (n_monomials, degree) index tensor indicating the factors in each monomial
* sizes (n_polynomials,) index tensor giving the number of monomials in each polynomial
* n_input, the number of components of the input

The polynomials needed for the backwards pass have the same form. See
:func:`polynomial_derivative` and :doc:`/user_guide/ckernels`.
"""

import itertools
import string

import torch
import torch.nn.functional as F

# Sums over tensor indices in einsum notation. Entry i gives I[i] in
# polynomials_pytorch.calc_invariants. If you change the order in one
# place, be sure to change it in the other as well.
HOP_INVARIANTS = (
    "",
    "i,i",
    "ij,ij",
    "ij,ik,jk",
    "ijk,ijk",
    "ijk,ijl,abk,abl",
    "i,ij,j",
    "i,ij,jk,k",
    "i,j,k,ijk",
    "i,ijk,jkl,l",
    "ij,jkl,ikl",
    "ij,jk,ilm,klm",
    "ij,ijk,kab,ab",
    # Additional contractions from Fig. 5 of arXiv:2611.21308v1. Keep the
    # original columns above in place, then add the rank-four contractions
    # and the two higher-degree corrections for planar rings (Appendix F).
    "ijkl,ijkl",
    "imjp,iklm,kljp",
    "ik,ikjl,jl",
    "ij,iklm,kljm",
    "ijo,iko,kmlp,lmjp",
    "ijp,iko,kmlo,lmjp",
    "ljp,iko,kmio,lmjp",
    "ijk,lmn,il,jm,kn",
    # Without opt_einsum, torch contracts from left to right. Interleave ranks
    # three and four to avoid forming the outer product of all four rank-three tensors.
    "def,gfda,abc,lebj,jkl,ihck,ghi",
)


def _repeated_pairs(indices):
    """Group disjoint pairs of factors which give the same tensor contraction."""
    # Each input tensor is symmetric. Only its rank and the number of indices
    # contracted with the other tensor matter, not the names of the indices.
    # Put the lower rank first so the free indices always have the same order.
    groups = {}
    order = sorted(range(len(indices)), key=lambda i: len(indices[i]))
    for i, j in itertools.combinations(order, 2):
        a, b = indices[i], indices[j]
        shared = set(a).intersection(b)
        if not shared or len(shared) == len(a) == len(b):
            continue
        pairs = groups.setdefault((len(a), len(b), len(shared)), [])
        if any(i in pair or j in pair for pair in pairs):
            continue  # We can only replace each factor once.
        pairs.append((i, j))
    return {pair: uses for pair, uses in groups.items() if len(uses) >= 2}


def _pair_size(pair):
    """Number of independent components in the two groups of free indices."""
    p, q, k = pair
    return (2 * (p - k) + 1) * (2 * (q - k) + 1)


def _pair_polynomials(pair, bases):
    """Compute the independent components of a pair contraction and their Cartesian basis."""
    p, q, k = pair
    a, b = p - k, q - k
    # For example, (3, 4, 2) gives U[x,y,z] = sum_ij T[x,i,j] H[i,j,y,z].
    # U is symmetric and traceless in y,z, but NOT in all three indices.
    # In general we have two separate groups of a and b free indices.
    left = bases[a].reshape(-1, 2 * a + 1)
    right = bases[b].reshape(-1, 2 * b + 1)
    basis = torch.kron(left, right).reshape((3,) * (a + b) + (-1,))

    # Sum over the first k Cartesian indices, leaving the two component
    # indices last. Each remaining Cartesian entry is a quadratic polynomial.
    axes = list(range(k))
    coefs = torch.tensordot(bases[p], bases[q], dims=(axes, axes)).movedim(a, -2)

    # As in cartesian_irreducible_mapping, keep sorted indices without a
    # trailing zz. The trace determines zz from xx and yy in each group.
    def free_indices(rank):
        return [i for i in itertools.combinations_with_replacement(range(3), rank) if i[-2:] != (2, 2)]

    offsets = torch.tensor([p**2, q**2])
    polynomials = [_collect_terms(coefs[i + j], offsets) for i in free_indices(a) for j in free_indices(b)]
    return polynomials, basis


def _collect_terms(coef_tensor, offsets):
    # Sort the indices within each monomial so that e.g. x[0]*x[1] and
    # x[1]*x[0] get added together, including when contracting equal ranks.
    nonzero = coef_tensor.nonzero()
    terms, inverse = (nonzero + offsets).sort(dim=1).values.unique(dim=0, return_inverse=True)
    coefs = coef_tensor.new_zeros(terms.shape[0]).index_add_(0, inverse, coef_tensor[tuple(nonzero.T)])
    keep = coefs != 0
    return coefs[keep], terms[keep]


def invariant_polynomial(invariant, bases, pairs=(), intermediate=None):
    """
    Computes the polynomial for one invariant. For example, ``"i,ij,j"``
    specifies the product of a vector, a second order tensor and a vector,
    summed over i and j.

    :param invariant: indices to sum over, in einsum notation
    :param bases: dictionary giving the Cartesian basis of shape ``(3,)*l + (2*l+1,)`` for each order l
    :param pairs: pairs of factors to replace by the intermediate tensor
    :param intermediate: Cartesian basis and input column offset of that tensor
    :return: coefs and terms for the polynomial in the tensor components
    """
    indices = invariant.split(",")
    # The components of order l start at l**2. The intermediate, if needed,
    # follows all the original components, regardless of its number of indices.
    replaced = {i for pair in pairs for i in pair}
    factors = [(s, bases[len(s)], len(s) ** 2) for i, s in enumerate(indices) if i not in replaced]
    for i, j in pairs:
        a, b = indices[i], indices[j]
        shared = set(a).intersection(b)
        free = "".join(c for c in a + b if c not in shared)
        factors.append((free, *intermediate))

    # Leave one extra index for each tensor. These indices tell us which
    # components multiply each coefficient.
    labels, maps, offsets = zip(*factors)
    extra = [c for c in string.ascii_letters if c not in invariant][: len(factors)]
    equation = ",".join(i + e for i, e in zip(labels, extra, strict=True)) + "->" + "".join(extra)
    return _collect_terms(torch.einsum(equation, *maps), torch.tensor(offsets))


def _polynomial_table(polynomials, n_input):
    degree = max(terms.shape[1] for _, terms in polynomials)
    coefs = torch.cat([coefs for coefs, _ in polynomials])
    terms = torch.cat([F.pad(terms, (0, degree - terms.shape[1]), value=-1) for _, terms in polynomials])
    sizes = torch.tensor([len(coefs) for coefs, _ in polynomials])
    return coefs, terms, sizes, n_input


def _invariant_basis(l_max, n_max, bases):
    # Move to the CPU before converting, since MPS has no double precision.
    bases = {l: b.detach().cpu().to(torch.float64) for l, b in bases.items()}
    bases[0] = bases[0].reshape(1)  # The order 0 basis is stored with shape (1, 1).
    invariants = []
    for invariant in HOP_INVARIANTS:
        indices = invariant.split(",")
        if len(indices) <= n_max and max(map(len, indices)) <= l_max:
            invariants.append(invariant)
    return invariants, bases


def hop_polynomial_stages(l_max, n_max, bases, *, factor=True):
    """Build the invariant table, optionally preceded by one table of shared intermediate components."""
    with torch.device("cpu"):
        invariants, bases = _invariant_basis(l_max, n_max, bases)
        n_input = (l_max + 1) ** 2

        # TODO: make better system for deciding on intermediates.
        # Writing and reading another tensor costs a kernel launch and memory.
        # Only introduce one when we can use it at least three times in a single
        # invariant. Prefer more uses, then fewer components to store. For Eq. (9)
        # this selects (3, 4, 2) with 15 components over (3, 4, 1) with 35.
        best_pair = None
        best_score = (0, 0)
        if factor and n_max >= 6:  # Three disjoint pairs require at least six factors.
            repeated = {s: _repeated_pairs(s.split(",")) for s in invariants}
            for groups in repeated.values():
                for pair, uses in groups.items():
                    if len(uses) < 3:
                        continue
                    score = len(uses), -_pair_size(pair)
                    if score > best_score:
                        best_pair, best_score = pair, score

        if best_pair is None:
            return (_polynomial_table([invariant_polynomial(s, bases) for s in invariants], n_input),)

        components, basis = _pair_polynomials(best_pair, bases)
        polynomials = []
        for invariant in invariants:
            # Once we have the intermediate we can reuse it for smaller invariants
            # too. For instance ijp,iko,kmlo,lmjp becomes the squared norm of U.
            pairs = repeated[invariant].get(best_pair, ())
            polynomials.append(invariant_polynomial(invariant, bases, pairs, (basis, n_input)))
        return _polynomial_table(components, n_input), _polynomial_table(polynomials, n_input + len(components))


def hop_polynomials(l_max, n_max, bases):
    """
    Computes the polynomials for the invariants used in calc_invariants, in the same order,
    expanded in the original inputs without introducing intermediate tensors.

    :param l_max: maximum tensor order
    :param n_max: maximum number of tensors multiplied together in an invariant
    :param bases: dictionary giving the Cartesian basis for each order through l_max
    :return: coefs, terms, sizes and n_input as described above
    """
    return hop_polynomial_stages(l_max, n_max, bases, factor=False)[0]


def polynomial_derivative(coefs, terms, sizes, n_input):
    """
    Computes the polynomials needed in the backwards pass.

    If p is the result of evaluating the original polynomials at x, and g is the
    gradient of the loss with respect to p, we need ``sum_j g[j] * dp[j]/dx[i]``
    for each input i. This is a polynomial of the same degree in the combined
    inputs (x, g).

    :param coefs: (n_monomials,) floating point tensor of coefficients
    :param terms: (n_monomials, degree) index tensor indicating the factors in each monomial
    :param sizes: (n_polynomials,) number of monomials in each polynomial
    :param n_input: number of components of x
    :return: coefs, terms, sizes and n_input for the backwards pass
    """
    n_monomials, degree = terms.shape
    grad_terms = n_input + torch.repeat_interleave(torch.arange(len(sizes), device=terms.device), sizes)

    # For each occurrence of x[i] in a monomial of p[j], replace that factor
    # by g[j]. The indices for g start at n_input, just after the last component of x.
    replace = torch.eye(degree, dtype=torch.bool, device=terms.device)
    d_terms = torch.where(replace, grad_terms[:, None, None], terms[:, None, :])
    d_coefs = coefs[:, None].expand(n_monomials, degree)
    valid = terms >= 0
    wrt, d_terms, d_coefs = terms[valid], d_terms[valid], d_coefs[valid]

    # Add up like terms, keeping the -1 padding at the end. The first column
    # of the keys is the index i we differentiated with respect to, so unique
    # also puts the monomials for each component of the gradient together.
    d_terms = d_terms.sort(dim=1, descending=True).values
    keys, inverse = torch.cat([wrt[:, None], d_terms], dim=1).unique(dim=0, return_inverse=True)
    d_coefs = d_coefs.new_zeros(keys.shape[0]).index_add_(0, inverse, d_coefs)
    keep = d_coefs != 0
    wrt, d_terms, d_coefs = keys[keep, 0], keys[keep, 1:], d_coefs[keep]

    d_sizes = torch.bincount(wrt, minlength=n_input).to(sizes.dtype)
    return d_coefs, d_terms.to(terms.dtype), d_sizes, n_input + len(sizes)
