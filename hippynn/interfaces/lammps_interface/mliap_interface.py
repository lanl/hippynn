"""
Interface for creating LAMMPS MLIAP Unified models.
"""
# builtins
import copy
import math
import warnings

# base requirements
import numpy as np
import torch

# lammps interface class
from lammps.mliap.mliap_unified_abc import MLIAPUnified

# hippynn things.
from ...tools import device_fallback
from ... import settings
from .graph_setup import setup_LAMMPS_graph


# specifically for LAMMPS comms
from ...networks.hipnn import Hipnn, HipnnVec, HipnnQuad


LAMMPS_COMM_MODULES = (Hipnn, HipnnVec, HipnnQuad)


def check_distance_unit(distance_unit):
    """Raise ``ValueError`` unless ``distance_unit`` is ``None`` or a positive, finite number."""
    if distance_unit is not None and not (math.isfinite(distance_unit) and distance_unit > 0):
        raise ValueError(
            f"distance_unit must be a positive, finite number, the model's distance unit in LAMMPS distance "
            f"units (e.g. 10 for a model in nm and LAMMPS in angstroms), not {distance_unit!r}."
        )


class MLIAPInterface(MLIAPUnified):
    """
    Class for creating ML-IAP Unified model based on hippynn graphs.
    """

    def __init__(
        self,
        energy_node,
        element_types,
        ndescriptors=1,
        model_device=torch.device("cpu"),
        compute_dtype=torch.float32,
        energy_unit: float = None,
        distance_unit: float = None,
    ):
        """
        :param energy_node: Node for energy
        :param element_types: list of element names for LAMMPS ``pair_coeff``, one per species of the model,
            in the order of the model's ``possible_species`` without the padding species 0.
            ``element_types[k]`` is the name of species ``possible_species[k + 1]``.
        :param ndescriptors: the number of descriptors to report to LAMMPS
        :param model_device: the device to send torch data to (cpu or cuda). The interface uses the modules of the
            model it is given, so constructing it moves them to ``model_device`` and casts them to ``compute_dtype``.
            To keep the original model where it is, pass a copy of it (e.g. made with ``copy.deepcopy``).
        :param energy_unit: If present, multiply the result by the given energy units.
            If your model was trained in Hartree and your lammps script will operate in eV,
            use energy_unit = ase.units.Ha = 27.211386024367243
        :param distance_unit: If present, the model's distance unit in LAMMPS distance units. LAMMPS distances
            are divided by it, forces are divided by it, and the model's cutoff (``rcutfac``) is multiplied by it.
            If your model was trained to accept nm as input and LAMMPS uses angstroms,
            use distance_unit = ase.units.nm = 10.
        """
        check_distance_unit(distance_unit)
        super().__init__()
        if settings.PYTORCH_GPU_MEM_FRAC < 1.0:
            torch.cuda.set_per_process_memory_fraction(settings.PYTORCH_GPU_MEM_FRAC)
        self.element_types = element_types
        self.ndescriptors = ndescriptors
        self.model_device = model_device
        self.energy_unit = energy_unit
        self.distance_unit = distance_unit

        # Build the calculator
        self.rcutfac, self.species_set, self.graph = setup_LAMMPS_graph(energy_node)
        if distance_unit is not None:
            self.rcutfac *= distance_unit  # LAMMPS takes the cutoff in its own distance units.
        self.rcutfac_in_lammps_units = True
        self.nparams = sum(p.nelement() for p in self.graph.parameters())
        self.compute_dtype = compute_dtype
        self.species_set = self.species_set.to(model_device)
        self.graph.to(device=model_device, dtype=compute_dtype)

        self.clear_runtime_variables()

    def clear_runtime_variables(self):
        # Variables that will be populated at run time.
        self.mliap_data = None
        self.handles = []
        self._exchange_layers = None
        self.using_kokkos = None
        self.memory_set = None


    def compute_gradients(self, data):
        pass

    def compute_descriptors(self, data):
        pass

    def as_tensor(self, array):
        return torch.as_tensor(array, device=self.model_device)

    def empty_tensor(self, dimensions):
        return torch.empty(dimensions, device=self.model_device)

    def perform_setup(self):

        if self.memory_set is None:
            if settings.PYTORCH_GPU_MEM_FRAC < 1.0:
                torch.cuda.set_per_process_memory_fraction(settings.PYTORCH_GPU_MEM_FRAC)
            self.memory_set = True

        if self.using_kokkos is None:
            # Test if we are using lammps-kokkos or not. Is there a more clear way to do that?
            self.using_kokkos = "kokkos" in self.mliap_data.__class__.__module__.lower()

        if settings.COMM_FEATURES_LAMMPS:  # Setting the comm handles is selected
            if not self.handles:  # no handles have been installed yet
                if hasattr(self.mliap_data, "forward_exchange"):  # this is a compatible version of lammps
                    self.install_lammps_comm_hooks()
                else:
                    warnings.warn("Lammps feature communication was requested but not available in this "
                                  "version of lammps.")


    def install_lammps_comm_hooks(self):
        # Cache only the layers because other calculators may share these modules.
        # The first interaction already has the ghost positions supplied by LAMMPS.
        if self._exchange_layers is None:
            self._exchange_layers = tuple(
                layer
                for network in self.graph.modules()
                if isinstance(network, LAMMPS_COMM_MODULES)
                for layer in network.interaction_layers[1:]
            )
        for layer in self._exchange_layers:
            self.handles.append(layer.register_forward_pre_hook(self.comms_forward_pre_hook))
            self.handles.append(layer.register_full_backward_hook(self.comms_backward_hook))

    def uninstall_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def comms_forward_pre_hook(self, module, args):  # -> None or modified input
        """
        :param module: Torch Module for Interaction Layer
        :param args: list of arguments intercepted from module's forward, features input missing features in ghosts
        :return modded_args: list of arguments passed on to forward now with ghost inputs
        Invokes blocking MPI exchanges within LAMMPS to retrieve ghost inputs
        """
        local_in_features, *other_args = args

        global_in_features = local_in_features  # We can modify in-place in the forward_pre_hook

        self.mliap_data.forward_exchange(local_in_features, global_in_features,
                                         local_in_features.shape[1])

        return global_in_features, *other_args

    def comms_backward_hook(self, module, grad_input, grad_output):
        """
        :param module: Torch Module for Interaction Layer
        :param grad_input: Gradient (of atom energies) with respect to inputs of forward, only features missing comms.
        :param grad_output: list of arguments intercepted from module's forward, missing ghost inputs
        :return modded_grad_input: Gradient with respect to inputs now with comms.
        Invokes blocking MPI exchanges within LAMMPS to retrieve ghost inputs

        The gradient with respect to the input features in grad_input contains
        contributions to gradients for other ranks within this rank's ghosts and is
        missing contributions to this rank's owned atoms on other ranks. After
        comms, modded_grad_input will have zero'ed out the ghosts (sent to other
        processors) and added gradient contributions from other rank's ghosts into
        this rank's owned atoms.
        """

        # Only the gradients with respect to the first input need changes
        local_grad_in_features, *rest_grad_in = grad_input

        # Can't modify in-place in backward_hook
        global_grad_in_features = local_grad_in_features.detach().clone()  # Copy entire tensor

        # Comms from ghosts into owned atoms is a "reverse" comms in LAMMPS
        self.mliap_data.reverse_exchange(local_grad_in_features, global_grad_in_features,
                                         local_grad_in_features.shape[1])

        return global_grad_in_features, *rest_grad_in

    def compute_forces(self, data):
        """
        :param data: MLIAPData object (provided internally by lammps)
        :return None
        This function writes results to the input `data`.
        """

        has_local_atoms = data.nlistatoms > 0
        # Even ranks that own no atoms must exchange features and gradients for their ghosts.
        if not has_local_atoms and not (settings.COMM_FEATURES_LAMMPS and hasattr(data, "forward_exchange")):
            data.energy = 0.0
            return
        nlocal = self.as_tensor(data.nlistatoms)

        self.mliap_data = data  # hook data onto the (persistent) object for, e.g., comms hooks. This is needed!
        try:
            self.perform_setup()

            # LAMMPS data may live on a different device than the model; results are written back to its device.
            elems = torch.as_tensor(data.elems) if data.ntotal > 0 else None
            if elems is None:
                # The graph's padding indexer expects a species slot. Species zero is masked
                # out before interaction layers, so communication still gets zero atom rows.
                z_vals = self.species_set.new_zeros((1, 1))
            else:
                species_index = elems.to(device=self.model_device, dtype=torch.int64).reshape(1, data.ntotal)
                z_vals = self.species_set[species_index + 1]
            npairs = data.npairs

            if npairs > 0:
                pair_i = self.as_tensor(data.pair_i).type(torch.int64)
                pair_j = self.as_tensor(data.pair_j).type(torch.int64)
                rij = self.as_tensor(data.rij).type(self.compute_dtype)
            else:
                pair_i = self.empty_tensor(0).type(torch.int64)
                pair_j = self.empty_tensor(0).type(torch.int64)
                rij = self.empty_tensor([0, 3]).type(self.compute_dtype)

            if self.distance_unit is not None:
                rij = rij / self.distance_unit

            # note your sign for rij might need to be +1 or -1, depending on how your implementation works
            inputs = [z_vals, pair_i, pair_j, -rij, nlocal]
            atom_energy, total_energy, fij = self.graph(*inputs)
        finally:
            self.mliap_data = None
            if self.handles:
                self.uninstall_hooks()

        if not has_local_atoms and not npairs:
            data.energy = 0.0
            return

        # convert units
        if self.energy_unit is not None:
            atom_energy = self.energy_unit * atom_energy
            total_energy = self.energy_unit * total_energy
            fij = self.energy_unit * fij

        if self.distance_unit is not None:
            fij = fij / self.distance_unit

        # Write data back. Kokkos and non-kokkos interfaces have diverged, so slightly different paths.
        if self.using_kokkos:
            return_device = elems.device
        else:
            return_device = "cpu"

        atom_energy = atom_energy.squeeze(1).detach().to(return_device)
        total_energy = total_energy.detach().to(return_device)
        data.energy = total_energy.item()

        f = torch.as_tensor(data.f)
        fij = fij.type(f.dtype).detach().to(return_device)

        if not self.using_kokkos:
            # write back to data.eatoms directly.
            fij = fij.numpy()
            data.eatoms = atom_energy.numpy().astype(np.double)
            if npairs > 0:
                data.update_pair_forces(fij)
        else:
            # view to data.eatoms using pytorch, and write into the view.
            if has_local_atoms:
                eatoms = torch.as_tensor(data.eatoms, device=return_device)
                eatoms.copy_(atom_energy)
            if npairs > 0:
                if return_device.type == "cpu":
                    data.update_pair_forces_cpu(fij)
                else:
                    data.update_pair_forces_gpu(fij)

    def __getstate__(self):
        state = self.__dict__.copy()
        # LAMMPS attaches a live Cython object here and supplies a new one when it loads the model.
        state["interface"] = None
        state["_exchange_layers"] = None
        # Save CPU copies, so the file loads without the model device and this interface and its model stay put.
        state["species_set"] = self.species_set.cpu()
        # Seeding the memo with CPU copies of the tensors keeps the copy from duplicating them on their device.
        # Anything in the model that refers back to this interface, such as a user's hook, must not copy it.
        memo = {id(self): self}
        for parameter in self.graph.parameters():
            memo[id(parameter)] = torch.nn.Parameter(parameter.detach().cpu(), requires_grad=parameter.requires_grad)
        for buffer in self.graph.buffers():
            memo[id(buffer)] = buffer.detach().cpu()
        state["graph"] = copy.deepcopy(self.graph, memo).cpu()
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        try:
            torch.ones(0).to(self.model_device)
        except RuntimeError:
            fallback = device_fallback()
            warnings.warn(f"Model device ({self.model_device}) not found, falling back to f{fallback}")
            self.model_device = fallback

        if not hasattr(self, "energy_unit"):
            self.energy_unit = None
        if not hasattr(self, "distance_unit"):
            self.distance_unit = None
        check_distance_unit(self.distance_unit)  # Earlier versions saved any value.
        if self.distance_unit is not None and not getattr(self, "rcutfac_in_lammps_units", False):
            self.rcutfac *= self.distance_unit  # Earlier versions kept the cutoff in model units.
        self.rcutfac_in_lammps_units = True

        # Earlier versions saved the model with this interface's comm hooks on it; each evaluation installs its own.
        for module in self.graph.modules():
            for hooks in (module._forward_pre_hooks, module._backward_hooks):
                for key, hook in list(hooks.items()):
                    if getattr(hook, "__self__", None) is self:
                        del hooks[key]

        self.species_set = self.species_set.to(self.model_device)
        self.graph.to(self.model_device)
        self.clear_runtime_variables()


