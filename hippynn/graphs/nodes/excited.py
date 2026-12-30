"""
Nodes for excited state modeling.
"""
from typing import Tuple
import torch

from ...layers import excited as excited_layers
from .. import IdxType, find_unique_relative
from .base import AutoModule, SingleNode, ExpandParents, MultiNode
from .loss import _BaseCompareLoss
from .tags import Energies, HAtomRegressor, Network, AtomIndexer


class StateEnergyNode(Energies, ExpandParents, AutoModule, SingleNode):
    """
    Select the energy of one state from a multi-target energy, for example to compute
    its forces or to run dynamics on that state.
    """

    input_names = ("energies",)
    auto_module_class = excited_layers.StateEnergy
    auto_module_kwargs = ("state",)
    index_state = IdxType.Systems

    parent_expander.assertlen(1)
    parent_expander.get_main_outputs()

    def __init__(self, name, parents, state, **kwargs):
        """
        :param name: name of the node
        :param parents: the energy node, with one target for each state
        :param state: index of the state, starting from 0
        """
        self.state = state
        super().__init__(name, self.expand_parents(parents), state=state, **kwargs)


class NACRNode(AutoModule, SingleNode):
    """
    Compute the non-adiabatic coupling vector multiplied by the energy difference
    between two states.
    """

    input_names = "charges i", "charges j", "coordinates", "energy i", "energy j"
    auto_module_class = excited_layers.NACR

    def __init__(self, name: str, parents: Tuple, module="auto", module_kwargs=None, **kwargs):
        """Automatically build the node for calculating NACR * ΔE between two states i
        and j.

        :param name: name of the node
        :type name: str
        :param parents: parents of the NACR node in the sequence of (charges i, \
                charges j, positions, energy i, energy j)
        :type parents: Tuple
        :param module: _description_, defaults to "auto"
        :type module: str, optional
        :param module_kwargs: keyword arguments passed to the corresponding layer,
            defaults to None
        :type module_kwargs: dict, optional
        """

        self.module_kwargs = {}
        if module_kwargs is not None:
            self.module_kwargs.update(module_kwargs)
        charges1, charges2, positions, energy1, energy2 = parents
        positions.requires_grad = True
        self.index_state = IdxType.Systems
        # self.index_state = positions.index_state
        parents = (
            charges1.main_output,
            charges2.main_output,
            positions,
            energy1.main_output,
            energy2.main_output,
        )
        super().__init__(name, parents, module=module, **kwargs)


class NACRMultiStateNode(AutoModule, SingleNode):
    """
    Compute the non-adiabatic coupling vector multiplied by the energy difference
    between all pairs of states.
    """

    input_names = "charges", "coordinates", "energies"
    auto_module_class = excited_layers.NACRMultiState

    def __init__(self, name, parents, module="auto", module_kwargs=None, **kwargs):
        """Automatically build the node for calculating NACR * ΔE between all pairs of
        states.

        :param name: name of the node
        :type name: str
        :param parents: parents of the NACR node in the sequence of (charges, \
                positions, energies)
        :type parents: Tuple
        :param module: _description_, defaults to "auto"
        :type module: str, optional
        :param module_kwargs: keyword arguments passed to the corresponding layer,
            defaults to None
        :type module_kwargs: dict, optional
        """

        self.module_kwargs = {}
        if module_kwargs is not None:
            self.module_kwargs.update(module_kwargs)
        charges, positions, energies = parents
        positions.requires_grad = True
        self.index_state = IdxType.Systems
        # self.index_state = positions.index_state
        parents = (
            charges.main_output,
            positions,
            energies.main_output,
        )
        super().__init__(name, parents, module=module, **kwargs)


class LocalEnergyNode(Energies, ExpandParents, HAtomRegressor, MultiNode):
    """
    Predict a localized energy, with contributions from implicitly computed atoms.
    """

    input_names = "hier_features", "system_index", "atom index", "n_systems", "n_atoms_max"
    output_names = "mol_energy", "atom_energy", "atom_preenergy", "atom_probabilities", "atom_propensities"
    main_output_name = "mol_energy"
    output_index_states = IdxType.Systems, IdxType.Atoms, IdxType.Atoms, IdxType.Atoms, IdxType.Atoms
    auto_module_class = excited_layers.LocalEnergy

    @parent_expander.match(Network)
    def expansion0(self, net, *, purpose, **kwargs):
        pdindexer = find_unique_relative(net, AtomIndexer, why_desc=purpose)
        return net, pdindexer

    @parent_expander.match(Network, AtomIndexer)
    def expansion1(self, net, pdindexer, **kwargs):
        return net, pdindexer.system_index, pdindexer.atom_index, pdindexer.n_systems, pdindexer.n_atoms_max

    parent_expander.assertlen(5)

    def __init__(self, name, parents, first_is_interacting=False, module="auto", **kwargs):
        parents = self.expand_parents(parents)
        self.module_kwargs = {"first_is_interacting": first_is_interacting}
        super().__init__(name, parents, module=module, **kwargs)

    def auto_module(self):
        network = find_unique_relative(self, Network).torch_module
        return self.auto_module_class(network.feature_sizes, **self.module_kwargs)


def _mae_with_phases(predict: torch.Tensor, true: torch.Tensor):
    """MAE with phases

    :param predict: predicted values
    :type predict: torch.Tensor
    :param true: true values
    :type true: torch.Tensor
    :return: MAE with phases
    :rtype: torch.Tensor
    """

    errors = torch.minimum(
        torch.linalg.norm(true - predict, ord=1, dim=-1),
        torch.linalg.norm(true + predict, ord=1, dim=-1),
    )
    # errors = absolute_errors(predict, true)
    return torch.sum(errors) / predict.numel()


def _mse_with_phases(predict: torch.Tensor, true: torch.Tensor):
    """MSE with phases

    :param predict: predicted values
    :type predict: torch.Tensor
    :param true: true values
    :type true: torch.Tensor
    :return: MSE with phases
    :rtype: torch.Tensor
    """

    errors = torch.minimum(
        torch.linalg.norm(true - predict, dim=-1),
        torch.linalg.norm(true + predict, dim=-1),
    )
    # errors = absolute_errors(predict, true) ** 2
    return torch.sum(errors**2) / predict.numel()


class MAEPhaseLoss(_BaseCompareLoss, op=_mae_with_phases):
    pass


class MSEPhaseLoss(_BaseCompareLoss, op=_mse_with_phases):
    pass
