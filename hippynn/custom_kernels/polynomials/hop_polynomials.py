"""
Representation of the HIP-HOP invariants as polynomials in the components of the tensor features.

A collection of polynomials is stored as its monomials, using:

- coefs, shape (n_monomials,): the coefficient of each monomial.
- terms, shape (n_monomials, degree): the input components multiplied in each monomial, padded with -1.
- sizes, shape (n_polynomials,): the number of monomials in each polynomial, whose monomials are contiguous.
- n_input: the number of input components.

The gradient of a collection of polynomials p(x), contracted with the gradient g of the output,
is again a collection of polynomials in the input (x, g), so polynomials can be differentiated to any order.
"""
import string
import torch
import torch.nn.functional as F

# Einsum contractions of tensor features of each order, in the same order as
# hippynn.custom_kernels.polynomials.polynomials_pytorch.calc_invariants computes them.
# Keep in sync with calc_invariants by hand: entry i is its I[i].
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
)


def invariant_polynomial(invariant, bases):
    """
    :param invariant: einsum contraction of tensors, where the order of each tensor is its number of indices.
    :param bases: dict mapping each order l to the cartesian basis of shape (3,)*l + (2l+1,)
    :return: coefs, terms of the invariant as a polynomial in the irreducible components of all orders.
    """
    indices = invariant.split(",")
    # Contract the bases, keeping the basis axis of each tensor, to get coefficients of all monomials.
    extra = [c for c in string.ascii_letters if c not in invariant][: len(indices)]
    equation = ",".join(i + e for i, e in zip(indices, extra, strict=True)) + "->" + "".join(extra)
    coef_tensor = torch.einsum(equation, *(bases[len(i)] for i in indices))

    # Components of order l start at l**2 in the input. Sort terms of each monomial to combine like terms.
    nonzero = coef_tensor.nonzero()
    offsets = torch.tensor([len(i) ** 2 for i in indices])
    terms, inverse = (nonzero + offsets).sort(dim=1).values.unique(dim=0, return_inverse=True)
    coefs = coef_tensor.new_zeros(terms.shape[0]).index_add_(0, inverse, coef_tensor[tuple(nonzero.T)])
    keep = coefs != 0
    return coefs[keep], terms[keep]


def hop_polynomials(l_max, n_max, bases):
    """
    :param l_max: maximum tensor order.
    :param n_max: maximum number of tensors in each invariant.
    :param bases: dict mapping each order up to l_max to its cartesian basis.
    :return: coefs, terms, sizes, n_input of the invariants as computed by calc_invariants.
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
    Computes the polynomials sum_j g_j dp_j/dx_i for each input component i, with input (x, g).

    :return: coefs, terms, sizes, n_input of the derivative polynomials, with the same degree.
    """
    n_monomials, degree = terms.shape
    grad_terms = n_input + torch.repeat_interleave(torch.arange(len(sizes), device=terms.device), sizes)

    # Differentiate each monomial with respect to the term in each position, replacing it by the output gradient.
    replace = torch.eye(degree, dtype=torch.bool, device=terms.device)
    d_terms = torch.where(replace, grad_terms[:, None, None], terms[:, None, :])
    d_coefs = coefs[:, None].expand(n_monomials, degree)
    valid = terms >= 0
    wrt, d_terms, d_coefs = terms[valid], d_terms[valid], d_coefs[valid]

    # Combine like terms; sorting descending keeps the -1 padding last. Unique sorts monomials by wrt.
    d_terms = d_terms.sort(dim=1, descending=True).values
    keys, inverse = torch.cat([wrt[:, None], d_terms], dim=1).unique(dim=0, return_inverse=True)
    d_coefs = d_coefs.new_zeros(keys.shape[0]).index_add_(0, inverse, d_coefs)
    keep = d_coefs != 0
    wrt, d_terms, d_coefs = keys[keep, 0], keys[keep, 1:], d_coefs[keep]

    d_sizes = torch.bincount(wrt, minlength=n_input).to(sizes.dtype)
    return d_coefs, d_terms.to(terms.dtype), d_sizes, n_input + len(sizes)
