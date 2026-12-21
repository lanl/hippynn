import warnings

import torch

from .. import indexers


class PerAtom(torch.nn.Module):
    def forward(self, features, species):
        n_atoms = (species != 0).type(features.dtype).sum(dim=1)
        return features / n_atoms.unsqueeze(1)


class VecMag(torch.nn.Module):
    """
    Magnitude of vectors along the last dimension, e.g. xyz components of forces or dipoles.
    """

    # Modules saved before `keepdim` existed have no instance attribute and fall back
    # to this class-level value, which reproduces their original behavior.
    keepdim: bool = False

    def __init__(self, keepdim: bool = True):
        """
        :param keepdim: If True, keep the last dimension with size 1, e.g. shape (n_systems, 1) for system-level targets.
           If False, drop it, e.g. shape (n_pairs,) for pair distances.
        """
        super().__init__()
        self.keepdim = keepdim

    def get_extra_state(self):
        return {"keepdim": self.keepdim}

    def set_extra_state(self, state):
        self.keepdim = state["keepdim"]

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # State saved before `keepdim` existed (e.g. old savegraph records) has no extra state; it was 1-d.
        state_dict.setdefault(prefix + "_extra_state", {"keepdim": False})
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, vector_feature):
        return torch.norm(vector_feature, dim=-1, keepdim=self.keepdim)


class CombineEnergy(torch.nn.Module):
    """
    Combines the energies (molecular and atom energies) from two different 
    nodes, e.g. HEnergy, Coulomb, or ScreenedCoulomb Energy Nodes. 
    """
    def __init__(self):
        super().__init__()
        self.summer = indexers.MolSummer()

    def forward(self, atom_energy_1, atom_energy_2, system_index, n_systems):
        """
        :param: atom_energy_1 per-atom energy from first node. 
        :param: atom_energy_2 per atom energy from second node. 
        :param: system_index the molecular index for atoms in the batch
        :param: total number of molecules in the batch
        :return: Total Energy
        """
        total_atom_energy = atom_energy_1 + atom_energy_2
        mol_energy = self.summer(total_atom_energy, system_index, n_systems)
        
        return mol_energy, total_atom_energy
