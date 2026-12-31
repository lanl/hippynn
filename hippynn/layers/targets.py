"""
Layers for target prediction such as Energy and Charge
"""

import torch

from .._deprecations import _DeprecatedNamesMixin

from . import indexers
from . import hiplayers


class HEnergy(torch.nn.Module):
    """
    Predict a system-level scalar such as energy from a sum over local components.
    """

    def __init__(self, feature_sizes, first_is_interacting=False, n_target=1):
        """

        :param feature_sizes: size of features at each level
        :param first_is_interacting: whether to drop the first set of (non-interacting) features.
        :param n_target: number of items to regress to.
        """

        super().__init__()
        self.first_is_interacting = first_is_interacting
        if first_is_interacting:
            feature_sizes = feature_sizes[1:]

        self.feature_sizes = feature_sizes

        self.summer = indexers.MolSummer()
        self.n_terms = len(feature_sizes)
        biases = (first_is_interacting, *(True for _ in range(self.n_terms - 1)))

        self.layers = torch.nn.ModuleList(
            torch.nn.Linear(nf, n_target, bias=bias) for nf, bias in zip(feature_sizes, biases, strict=True)
        )

    def forward(self, all_features, system_index, n_systems):
        """
        Pytorch Enforced Forward function

        :param: all_features a list of feature tensors:
        :param: system_index the molecular index for atoms in the batch
        :param: total number of molecules in the batch
        :return: Total Energy
        """
        if self.first_is_interacting:
            all_features = all_features[1:]

        partial_energies = [lay(x) for x, lay in zip(all_features, self.layers, strict=True)]
        partial_terms = [self.summer(x, system_index, n_systems) for x in partial_energies]
        partial_sums = compute_partial_sums(partial_terms)

        total_atomen = sum(partial_energies)
        total_energies = self.summer(total_atomen, system_index, n_systems)

        total_hier, total_atom_hier, mol_hier, batch_hier = compute_hierarchicality(
            partial_energies, self.summer, system_index, n_systems
        )

        return total_energies, total_atomen, partial_sums, total_hier, total_atom_hier, mol_hier, batch_hier


def compute_partial_sums(terms):
    """
    Running sums of a list of hierarchical terms.

    :param terms: list of contributions, one per hierarchical level
    :return: list of the sums of the terms up to and including each level
    """
    partial_sums = [terms[0]]
    for x in terms[1:]:
        partial_sums.append(x + partial_sums[-1])
    return partial_sums


def compute_hierarchicality(partial_terms, summer, system_index, n_systems):
    """
    Hierarchicality measures for a hierarchical sum of atom-level terms, such as energies or charges.

    Each term compares the squared contribution of a level to the squared contribution of the previous level.

    :param partial_terms: list of atom-level contributions, one per hierarchical level
    :param summer: module summing atom quantities into systems
    :param system_index: system index for each atom
    :param n_systems: number of systems in the batch
    :return: system hierarchicality (sum of atom ratios), atom hierarchicality,
       system hierarchicality (ratio of system sums), and batch hierarchicality (ratio of batch sums)
    """
    if len(partial_terms) > 1:
        partial_sq = [torch.square(x) for x in partial_terms]
        pairs = list(zip(partial_sq[1:], partial_sq[:-1], strict=True))
        partial_atom_hier = [x / (x + y) for x, y in pairs]
        mol_hier = [summer(x, system_index, n_systems) / summer(x + y, system_index, n_systems) for x, y in pairs]
        mol_hier = sum(mol_hier)
        partial_batch_hier = [x.sum() / (x.sum() + y.sum()) for x, y in pairs]
        batch_hier = sum(partial_batch_hier)
        total_atom_hier = sum(partial_atom_hier)
        total_hier = summer(total_atom_hier, system_index, n_systems)
    else:
        total_atom_hier = torch.zeros_like(partial_terms[0])
        total_hier = summer(total_atom_hier, system_index, n_systems)
        mol_hier = torch.zeros_like(total_hier)
        # 0-dim, matching the shape of the multi-level case.
        batch_hier = torch.zeros((), dtype=total_atom_hier.dtype, device=total_atom_hier.device)

    return total_hier, total_atom_hier, mol_hier, batch_hier


def subtract_vacuum_features(all_features, vacuum_features, encoding):
    """
    Subtract the vacuum features of each atom's species from the interacting features.

    The non-interacting features are dropped: any contribution from them would cancel exactly.

    :param all_features: list of feature tensors, one per hierarchical level
    :param vacuum_features: list of feature tensors for an isolated atom of each species
    :param encoding: one-hot species encoding of each atom
    :return: list of renormalized features for the interacting levels
    """
    vacuum_features = vacuum_features[1:]
    all_features = all_features[1:]

    encoding = encoding.to(all_features[0].dtype)
    vacuum_features_eachatom = [encoding @ f for f in vacuum_features]
    return [x - v for x, v in zip(all_features, vacuum_features_eachatom, strict=True)]


class HCharge(torch.nn.Module):
    """
    Predict an atom-level scalar such as charge from local features.
    """

    def __init__(self, feature_sizes, first_is_interacting=False, n_target=1):
        super().__init__()
        self.feature_sizes = feature_sizes

        self.summer = indexers.MolSummer()
        self.n_terms = len(feature_sizes)
        self.n_target = n_target
        biases = (first_is_interacting, *(True for _ in range(self.n_terms - 1)))
        self.layers = torch.nn.ModuleList(
            torch.nn.Linear(nf, n_target, bias=bias) for nf, bias in zip(feature_sizes, biases, strict=True)
        )

    def forward(self, all_features, system_index=None, n_systems=None):
        """
        :param all_features: a list of feature tensors
        :param system_index: system index for each atom
        :param n_systems: number of systems in the batch. Models saved with older versions do not have this and
           ``system_index``. Then the two system hierarchicalities are None.
        :return: charges, predicted charges summed at each layer, atom hierarchicality, system hierarchicality
           (sum of atom ratios), system hierarchicality (ratio of system sums), and batch hierarchicality
           (ratio of batch sums).
        """
        partial_charges = [lay(x) for x, lay in zip(all_features, self.layers, strict=True)]
        partial_sums = compute_partial_sums(partial_charges)
        total_charges = sum(partial_charges)

        if system_index is None:
            # Backwards compatibility: models saved by older versions don't supply the system indices, and have no `summer`.
            # The values for atoms and for the batch don't depend on the systems, so treat all atoms as one system.
            one_system = torch.zeros(len(total_charges), dtype=torch.long, device=total_charges.device)
            _, atom_hier, _, batch_hier = compute_hierarchicality(partial_charges, indexers.MolSummer(), one_system, 1)
            total_hier = mol_hier = None
        else:
            total_hier, atom_hier, mol_hier, batch_hier = compute_hierarchicality(partial_charges, self.summer, system_index, n_systems)

        return total_charges, partial_sums, atom_hier, total_hier, mol_hier, batch_hier


class LocalChargeEnergy(torch.nn.Module):
    def __init__(self, feature_sizes, first_is_interacting=False):
        super().__init__()
        self.feature_sizes = feature_sizes

        self.n_terms = len(feature_sizes)
        bias_state = (first_is_interacting, *(True for _ in range(self.n_terms - 1)))
        self.layers_lin = torch.nn.ModuleList(
            torch.nn.Linear(nf, 1, bias=bias) for nf, bias in zip(feature_sizes, bias_state, strict=True)
        )
        self.layers_quad = torch.nn.ModuleList(
            torch.nn.Linear(nf, 1, bias=bias) for nf, bias in zip(feature_sizes, bias_state, strict=True)
        )
        self.summer = indexers.MolSummer()

    def forward(self, charges, all_features, system_index, n_systems):

        partial_lin_terms = [lay(x) for x, lay in zip(all_features, self.layers_lin, strict=True)]
        partial_quad_terms = [lay(x) for x, lay in zip(all_features, self.layers_quad, strict=True)]

        total_lin = sum(partial_lin_terms)
        total_quad = sum(partial_quad_terms)

        atom_charge_energy = (total_quad * charges) ** 2 + total_lin
        molecule_charge_energy = self.summer(atom_charge_energy, system_index, n_systems)

        return molecule_charge_energy, atom_charge_energy


class HBondSymmetric(_DeprecatedNamesMixin, torch.nn.Module):
    _DEPRECATED_NAMES = {"n_dist": "n_sensitivities"}

    def __init__(
        self,
        feature_sizes,
        n_sensitivities,
        dist_soft_min,
        dist_soft_max,
        dist_hard_max,
        positive=False,
        symmetric=False,
        antisymmetric=False,
        sensitivity_type=hiplayers.InverseSensitivityModule,
        n_target=1,
        all_pairs=True,
    ):
        super().__init__()

        if symmetric and antisymmetric:
            raise ValueError("Bond-like prediction cannot be both symmetric and antisymmetric!")

        if antisymmetric and positive:
            raise ValueError("Bond-like prediction cannot be antisymmetric and positive!")

        self.sensitivity = sensitivity_type(n_sensitivities, dist_soft_min, dist_soft_max, dist_hard_max)
        self.feature_sizes = feature_sizes
        self.n_terms = len(feature_sizes)

        self.symmetric = symmetric
        self.antisymmetric = antisymmetric
        self.positive = positive
        self.n_target = n_target
        self.n_sensitivities = n_sensitivities
        if positive:
            self.biases = torch.nn.ParameterList(torch.nn.Parameter(torch.zeros(n_target)) for _ in feature_sizes)
        else:
            self.biases = None

        self.weights = torch.nn.ParameterList(
            torch.nn.Parameter(torch.zeros(n_sensitivities, n_target, nf, nf)) for nf in feature_sizes
        )
        for p in self.weights:
            torch.nn.init.xavier_normal_(p.data)

    def forward(self, all_features, pair_first, pair_second, pair_dist):

        weights = self.weights
        if self.symmetric:
            weights = [w + w.transpose(2, 3) for w in weights]
        if self.antisymmetric:
            weights = [w - w.transpose(2, 3) for w in weights]

        sense_vals = self.sensitivity(pair_dist)

        n_d, n_t, n_f, _ = self.weights[0].shape
        
        # NOTE: Old code left here for posterity. At the current moment (Aug 23), this code is far slower.
        # These are the contributions for each bond at a given sensitivity distance
        # bilinear takes shape (pair,feature1),(pair,feature2),(ndist*n_target,feature1,feature2)
        # and sums to pair,(ndist*n_target), which is reshaped.
        #partial_bond_dists = [
        #    torch.nn.functional.bilinear(
        #        f[pair_first],
        #        f[pair_second],
        #        w.reshape(self.n_sensitivities * self.n_target, f.shape[-1], f.shape[-1]),
        #        bias=None,
        #    ).reshape(-1, self.n_sensitivities, self.n_target)
        #    for f, w in zip(all_features, weights)
        #]
        # These are the contributions for each bond
        # multiply pair,ndist by pair,ndist,n_targets
        #partial_bonds = [(pbd * sense_vals.unsqueeze(2)).sum(dim=1) for pbd in partial_bond_dists]
        
        # NOTE: This code is faster now that pytorch as opt_einsum features built in.
        # Einsum implementation of combined partial_bond_dists and partial_bond operations..
        partial_bonds = [
            torch.einsum("bf,bg,bs,stfg->bt",f[pair_first],f[pair_second],sense_vals,w)
            for f,w in zip(all_features,weights, strict=True)
        ]
        

        if self.positive:
            partial_bonds = [pb + b for pb, b in zip(partial_bonds, self.biases, strict=True)]

        total_bonds = sum(partial_bonds)
        if self.positive:
            total_bonds = torch.nn.functional.softplus(total_bonds)

        if self.n_terms > 1:
            partial_bsq = [b ** 2 for b in partial_bonds]
            partial_hier = []
            for x, y in zip(partial_bsq[1:], partial_bsq[:-1], strict=True):
                total = x + y
                # Pairs beyond the cutoff have no contributions at all, so avoid 0 / 0.
                partial_hier.append(x / torch.where(total > 0, total, 1.0))
            bond_hier = sum(partial_hier)
        else:
            bond_hier = torch.zeros_like(total_bonds)
        
        return total_bonds, bond_hier


class AtomizationEnergy(torch.nn.Module):
    """
    Predict an energy which is exactly zero for isolated atoms, by subtracting the
    vacuum features of each atom's species at every interaction level.

    Initial weights are not decayed here; use ``hippynn.pretraining.hierarchical_energy_initialization``.
    """

    def __init__(self, feature_sizes, n_target=1):
        """
        :param feature_sizes: size of features at each level
        :param n_target: number of items to regress to.
        """
        super().__init__()
        
        feature_sizes = feature_sizes[1:]
        self.feature_sizes = feature_sizes

        self.summer = indexers.MolSummer()
        self.n_terms = len(feature_sizes)
        self.layers = torch.nn.ModuleList(torch.nn.Linear(nf, n_target, bias=False)
                                          for nf in feature_sizes)

        # This is hard-coded for this module, for compatibility with HEnergy
        # see how this operates in the `forward` method.
        self.first_is_interacting = True

    def forward(self, all_features, vacuum_features, encoding, system_index, n_systems):

        # The non-interacting features are dropped here,
        # this is why we hardcode first_is_interacting in the `__init__` method.
        renorm_features = subtract_vacuum_features(all_features, vacuum_features, encoding)

        # Compute!
        en_terms = [lay(r) for r, lay in zip(renorm_features, self.layers, strict=True)]
        total_atomen = sum(en_terms)
        total_energies = self.summer(total_atomen, system_index, n_systems)

        total_hier, total_atom_hier, mol_hier, batch_hier = compute_hierarchicality(en_terms, self.summer, system_index, n_systems)

        return total_energies, en_terms, total_hier, total_atomen, total_atom_hier, mol_hier, batch_hier


class AtomizationCharge(torch.nn.Module):
    """
    Predict an atom-level scalar such as charge which is exactly zero for isolated atoms, by subtracting the
    vacuum features of each atom's species at every interaction level, as in ``AtomizationEnergy``.

    Initial weights are not decayed here; use ``hippynn.pretraining.hierarchical_charge_initialization``.
    """

    def __init__(self, feature_sizes, n_target=1):
        """
        :param feature_sizes: size of features at each level
        :param n_target: number of items to regress to.
        """
        super().__init__()

        feature_sizes = feature_sizes[1:]
        self.feature_sizes = feature_sizes

        self.summer = indexers.MolSummer()
        self.n_terms = len(feature_sizes)
        self.n_target = n_target
        self.layers = torch.nn.ModuleList(torch.nn.Linear(nf, n_target, bias=False) for nf in feature_sizes)

        # Hard-coded, as for AtomizationEnergy: the non-interacting features are dropped in `forward`.
        self.first_is_interacting = True

    def forward(self, all_features, vacuum_features, encoding, system_index, n_systems):
        """
        :return: charges, predicted charges summed at each layer, atom hierarchicality, system hierarchicality
           (sum of atom ratios), system hierarchicality (ratio of system sums), and batch hierarchicality
           (ratio of batch sums), as for ``HCharge``.
        """
        renorm_features = subtract_vacuum_features(all_features, vacuum_features, encoding)

        partial_charges = [lay(r) for r, lay in zip(renorm_features, self.layers, strict=True)]
        partial_sums = compute_partial_sums(partial_charges)
        total_charges = sum(partial_charges)

        total_hier, atom_hier, mol_hier, batch_hier = compute_hierarchicality(partial_charges, self.summer, system_index, n_systems)

        return total_charges, partial_sums, atom_hier, total_hier, mol_hier, batch_hier
