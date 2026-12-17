"""
Pure pytorch implementation of hop_invariants.

See the :doc:`/user_guide/ckernels` section of the documentation for more information.
"""

import torch
from typing import Dict, List
from torch import Tensor
from ..registry import PolynomialKernels


# Note: We have encountered a memory leak when using torch.jit.script on this function.
# The order of the invariants I[i] must match HOP_INVARIANTS in hop_polynomials.
def calc_invariants(l_max: int, n_max: int, tensor_features, C: List[Tensor]):
    """
    Computes the rotational invariants of the tensor features in HIP-HOP-NN.

    We do the same calculation for each feature of each atom, so we combine
    the atom and feature indices into one index, with ``n_points = n_atoms * nf_out``.
    The number of components of each tensor feature is ``n_tensor = (l_max + 1)**2``.

    :param l_max: maximum tensor order
    :param n_max: maximum number of tensors multiplied together in an invariant
    :param tensor_features: (n_points, n_tensor) floating point tensor
    :param C: list of tensors giving the Cartesian basis for each order. The custom
        kernels assume the same basis as in HIP-HOP-NN when reusing polynomials.
    :return: invariants (n_points, n_invariants) floating point tensor
    """
    intermediates: Dict[str, Tensor] = {}
    invariants: Dict[int, Tensor] = {}
    im = intermediates
    I = invariants

    s = v = q = t = None

    if l_max == 0:
        s = tensor_features
    elif l_max == 1:
        s, v = tensor_features.split([1, 3], dim=-1)
    elif l_max == 2:
        s, v, q = tensor_features.split([1, 3, 5], dim=-1)
    elif l_max == 3:
        s, v, q, t = tensor_features.split([1, 3, 5, 7], dim=-1)
    elif l_max == 4:
        s, v, q, t, h = tensor_features.split([1, 3, 5, 7, 9], dim=-1)
    else:
        raise ValueError(f"Invalid l_max:{l_max}")

    I[0] = s.squeeze(-1)
    if l_max >= 1:
        if n_max >= 2:
            I[1] = (v * v).sum(dim=-1)  # no matmul required

    if l_max >= 2:
        if n_max >= 2:
            # a=im['a'] = torch.einsum('bij,bik->bjk',q,q) # n = 2
            # a=im['a'] = torch.einsum('bc,bd,ijc,ikd->bjk',q,q,C[2],C[2]) # n = 2
            # This is probably not the best way b/c it invovles 3^3 = 27 element arrays
            # if we just do q,q outer then we have 25?? maybe not a big deal?
            c2_perm = C[2].permute(2, 0, 1).reshape(5, 9)
            a_half = torch.matmul(q, c2_perm).reshape(-1, 3, 3)
            a = im["a"] = (a_half.unsqueeze(3) * a_half.unsqueeze(2)).sum(dim=1)

            # I[2] = torch.einsum('bii->b',a) # n=2
            # I[2] = torch.einsum('bii->b',a) # No change!
            I[2] = torch.diagonal(a, 0, 1, 2).sum(dim=-1)

        if n_max >= 3:
            # I[3] = torch.einsum('bij,bij->b',a,q)
            # I[3] = torch.einsum('bij,bc,ijc->b',a,q,C[2])
            c2_flat = C[2].reshape(9, 5)
            a2 = torch.matmul(a.reshape(-1, 9), c2_flat)
            I[3] = (a2 * q).sum(dim=-1)

            # c=im['c'] = torch.einsum('bij,bi->bj',q,v)
            # c=im['c'] = torch.einsum('bc,bi,ijc->bj',q,v,C[2])
            c = im["c"] = (a_half * v.unsqueeze(2)).sum(dim=1)  # 2 = torch.matmul(q,c2_perm)

            # I[6] = torch.einsum('bi,bi->b',c,v)
            # I[6] = torch.einsum('bi,bi->b',c,v) # No change!
            I[6] = (c * v).sum(dim=-1)  # # no matmul required

        if n_max >= 4:
            # I[7] = torch.einsum('bi,bi->b',c,c) # no change!
            I[7] = (c * c).sum(dim=-1)  # no matmul required

    if l_max >= 3:
        if n_max >= 2:
            # b=im['b'] = torch.einsum('bijk,bijm->bkm',t,t) #n = 2
            # b=im['b'] = torch.einsum('bc,bd,ijkc,ijmd->bkm',t,t,C[3],C[3])

            # seems very inefficient!! now involves 81 elements
            c3_perm = C[3].permute(3, 0, 1, 2).reshape(7, 27)
            b_half = torch.matmul(t, c3_perm).reshape(-1, 3, 3, 3)
            b = im["b"] = (b_half.unsqueeze(4) * b_half.unsqueeze(3)).sum(dim=(1, 2))

            # I[4] = torch.einsum('bii->b',b)
            # I[4] = torch.einsum('bii->b',b) # no change
            I[4] = torch.diagonal(b, 0, 1, 2).sum(dim=-1)

        if n_max >= 3:
            # d=im['d'] = torch.einsum('bijk,bi->bjk',t,v)
            # d=im['d'] = torch.einsum('bc,bi,ijkc->bjk',t,v,C[3])
            d = im["d"] = (b_half * v.unsqueeze(1).unsqueeze(1)).sum(-1)

            # I[10] = torch.einsum('bij,bij->b',b,q)
            # I[10] = torch.einsum('bij,bc,ijc->b',b,q,C[2])
            b2 = torch.matmul(b.reshape(-1, 9), c2_flat)  # flattened b graph
            I[10] = (b2 * q).sum(dim=-1)

        if n_max >= 4:
            # I[5] = torch.einsum('bij,bij->b',b,b)
            # I[5] = torch.einsum('bij,bij->b',b,b) # no change
            I[5] = (b * b).sum(dim=(-1, -2))

            # I[8] = torch.einsum('bi,bj,bij->b',v,v,d) # no change
            I[8] = (v.unsqueeze(2) * v.unsqueeze(1) * d).sum(dim=(-1, -2))

            # I[9] = torch.einsum('bi,bj,bij->b',v,v,b) # no change
            I[9] = (v.unsqueeze(2) * v.unsqueeze(1) * b).sum(dim=(-1, -2))

            # I[11] = torch.einsum('bij,bij->b',b,a) # no change
            I[11] = (b * a).sum(dim=(-1, -2))

            # e=im['e'] = torch.einsum('bijk,bij->bk',t,q)
            # e=im['e'] = torch.einsum('bc,bd,ijkc,ijd->bk',t,q,C[3],C[2])
            c3rs = C[3].reshape(9, 21).T
            c3c2 = (c3rs @ c2_flat).reshape(3, 7, 5)  # shape 21,(9x9),5-> 3,7,5
            c3c2_rs = c3c2.permute(1, 0, 2).reshape(7, 15)
            e_half = torch.matmul(t, c3c2_rs).reshape(-1, 3, 5)
            e = im["e"] = (e_half * q.unsqueeze(1)).sum(dim=2)

            # I[12] = torch.einsum('bi,bi->b',e,e)
            # I[12] = torch.einsum('bi,bi->b',e,e) # no change
            I[12] = (e * e).sum(dim=-1)

    # Figure 5 of arXiv:2611.21308v1. Use the Cartesian tensors directly here
    # so we can check the polynomial factorization against the original sums.
    # z is the point index. a_half and b_half above have ranks two and three.
    if l_max >= 4 and n_max >= 2:
        h_cart = (h @ C[4].reshape(81, 9).T).reshape(-1, 3, 3, 3, 3)
        I[13] = h_cart.square().flatten(1).sum(1)
        if n_max >= 3:
            I[14] = torch.einsum("zimjp,ziklm,zkljp->z", h_cart, h_cart, h_cart)
            I[15] = torch.einsum("zik,zikjl,zjl->z", a_half, h_cart, a_half)
            I[16] = torch.einsum("zij,ziklm,zkljm->z", a_half, h_cart, h_cart)
        if n_max >= 4:
            I[17] = torch.einsum("zijo,ziko,zkmlp,zlmjp->z", b_half, b_half, h_cart, h_cart)
            I[18] = torch.einsum("zijp,ziko,zkmlo,zlmjp->z", b_half, b_half, h_cart, h_cart)
            I[19] = torch.einsum("zljp,ziko,zkmio,zlmjp->z", b_half, b_half, h_cart, h_cart)

    if l_max >= 3 and n_max >= 5:
        I[20] = torch.einsum("zijk,zlmn,zil,zjm,zkn->z", b_half, b_half, a_half, a_half, a_half)
    if l_max >= 4 and n_max >= 7:
        # Interleave ranks three and four to avoid a large outer product if
        # opt_einsum is not installed and torch contracts from left to right.
        I[21] = torch.einsum("zdef,zgfda,zabc,zghi,zihck,zjkl,zlebj->z", b_half, h_cart, b_half, b_half, h_cart, b_half, h_cart)

    invariants = [invariants[i] for i in sorted(invariants.keys())]

    invars = torch.stack(invariants, dim=-1)
    return invars


pytorch_polynomial_kernels = PolynomialKernels("pytorch", calc_invariants)
