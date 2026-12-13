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
    "abc,def,ghi,jkl,ihck,gfda,lebj",
)


def invariant_polynomial(invariant, bases):
    """
    Computes the polynomial for one invariant. For example, ``"i,ij,j"``
    specifies the product of a vector, a second order tensor and a vector,
    summed over i and j.

    :param invariant: indices to sum over, in einsum notation
    :param bases: dictionary giving the Cartesian basis of shape ``(3,)*l + (2*l+1,)`` for each order l
    :return: coefs and terms for the polynomial in the irreducible tensor components
    """
    indices = invariant.split(",")
    # Do the indicated sums over Cartesian indices, leaving one extra index for
    # each tensor. These indices tell us which components multiply each coefficient.
    extra = [c for c in string.ascii_letters if c not in invariant][: len(indices)]
    equation = ",".join(i + e for i, e in zip(indices, extra, strict=True)) + "->" + "".join(extra)
    coef_tensor = torch.einsum(equation, *(bases[len(i)] for i in indices))

    # The components of order l start at l**2. Sort the indices within each
    # monomial so that e.g. x[0]*x[1] and x[1]*x[0] get added together.
    nonzero = coef_tensor.nonzero()
    offsets = torch.tensor([len(i) ** 2 for i in indices])
    terms, inverse = (nonzero + offsets).sort(dim=1).values.unique(dim=0, return_inverse=True)
    coefs = coef_tensor.new_zeros(terms.shape[0]).index_add_(0, inverse, coef_tensor[tuple(nonzero.T)])
    keep = coefs != 0
    return coefs[keep], terms[keep]


def hop_polynomials(l_max, n_max, bases):
    """
    Computes the polynomials for the invariants used in calc_invariants, in the same order.

    :param l_max: maximum tensor order
    :param n_max: maximum number of tensors multiplied together in an invariant
    :param bases: dictionary giving the Cartesian basis for each order through l_max
    :return: coefs, terms, sizes and n_input as described above
    """
    bases = {l: b.detach().to("cpu", torch.float64) for l, b in bases.items()}
    bases[0] = bases[0].reshape(1)  # The order 0 basis is stored with shape (1, 1).
    polynomials = []
    for invariant in HOP_INVARIANTS:
        indices = invariant.split(",")
        if len(indices) <= n_max and max(map(len, indices)) <= l_max:
            polynomials.append(invariant_polynomial(invariant, bases))

    degree = max(terms.shape[1] for _, terms in polynomials)
    coefs = torch.cat([coefs for coefs, _ in polynomials])
    terms = torch.cat([F.pad(terms, (0, degree - terms.shape[1]), value=-1) for _, terms in polynomials])
    sizes = torch.tensor([len(coefs) for coefs, _ in polynomials])
    return coefs, terms, sizes, (l_max + 1) ** 2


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
