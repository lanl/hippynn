import seqm
import torch
from seqm.seqm_functions.hcore import hcore
from seqm.seqm_functions.scf_loop import build_fock, final_orbital_analysis, make_scf_problem
from seqm.seqm_functions.scf_loop import normalize_scf_configuration, reshape_Hcore
from seqm.basics import Hamiltonian, Energy


class Hamiltonian_One(Hamiltonian):
    def __init__(self, seqm_parameters):
        super().__init__(seqm_parameters)

    def forward(self, molecule, themethod, P0=None):
        if molecule.has_d:
            raise NotImplementedError("SEQM_One modules do not support d orbitals.")
        M, w, rho0xi, rho0xj, riXH, ri = hcore(molecule)
        configuration = normalize_scf_configuration(
            molecule.has_d, self.sp2, self.scf_converger, self.eps, self.scf_backward_eps, molecule.verbose
        )
        problem = make_scf_problem(molecule, M, w, None)
        F = build_fock(problem, configuration, P0)
        Hcore = reshape_Hcore(M, molecule.nmol, molecule.molsize, molecule.has_d)
        e, charge, v = final_orbital_analysis(problem, configuration, F, self.eig)
        return F, e, P0, Hcore, w, charge, rho0xi, rho0xj, riXH, ri, None, v


class Energy_One(Energy):
    def __init__(self, seqm_parameters):
        super().__init__(seqm_parameters)
        self.hamiltonian = Hamiltonian_One(seqm_parameters)


from hippynn.interfaces.pyseqm_interface.seqm_modules import SEQM_Energy, SEQM_All, pack_par
from hippynn.interfaces.pyseqm_interface.seqm_modules import atomic_charges, compute_energy


class SEQM_One_Energy(SEQM_Energy):
    def __init__(self, seqm_parameters):
        super().__init__(seqm_parameters)
        self.energy = Energy_One(seqm_parameters)

    def forward(self, par_atom, coordinates, species, single_particle_density_matrix):
        learned_parameters = pack_par(self, species, par_atom)

        Etot_m_Eiso, Etot = compute_energy(
            self.energy, self.const, coordinates, species, learned_parameters, P0=single_particle_density_matrix
        )[:2]
        return Etot.reshape(-1, 1), Etot_m_Eiso.reshape(-1, 1)


class SEQM_One_All(SEQM_All):
    def __init__(self, seqm_parameters):
        super().__init__(seqm_parameters)
        self.energy = Energy_One(seqm_parameters)

    def forward(self, par_atom, coordinates, species, single_particle_density_matrix):
        learned_parameters = pack_par(self, species, par_atom)

        Etot_m_Eiso, Etot, Eelec, Enuc, Eiso, EnucAB, e, P, charge, notconverged = compute_energy(
            self.energy, self.const, coordinates, species, learned_parameters, P0=single_particle_density_matrix
        )
        atomic_charge = atomic_charges(self.const, species, P)

        return (
            Etot.reshape(-1, 1),
            Etot_m_Eiso.reshape(-1, 1),
            e,
            Eelec.reshape(-1, 1),
            Enuc.reshape(-1, 1),
            Eiso.reshape(-1, 1),
            atomic_charge,
        )


from hippynn.graphs.nodes.networks import Network
from hippynn.graphs.nodes.targets import HChargeNode  # , HBondNode
from hippynn.graphs.nodes.inputs import PositionsNode, SpeciesNode
from hippynn.graphs.nodes.base import InputNode
from hippynn.graphs.indextypes import IdxType
from hippynn.graphs.nodes.base import MultiNode, AutoModule, find_unique_relative, ExpandParents, SingleNode


class NotConvergedNode(InputNode):
    index_state = IdxType.Systems
    input_type_str = "notconverged"


class DensityMatrixNode(InputNode):
    index_state = IdxType.Systems
    input_type_str = "single_particle_density_matrix"


class SEQM_One_EnergyNode(ExpandParents, AutoModule, MultiNode):
    input_names = "par_atom", "Positions", "Species", "single_particle_density_matrix"
    output_names = "mol_energy", "Etot_m_Eiso"
    main_output_name = "Etot_m_Eiso"
    output_index_states = (IdxType.Systems,) * len(output_names)
    auto_module_class = SEQM_One_Energy

    @parent_expander.match(Network, DensityMatrixNode)
    def expand0(self, network, single_particle_density_matrix, seqm_parameters, decay_factor=1.0e-2, **kwargs):

        n_target_peratom = len(seqm_parameters["learned"])

        par_atom = HChargeNode(
            "SEQM_Atom_Params", network, module_kwargs=dict(n_target=n_target_peratom, first_is_interacting=True)
        )

        with torch.no_grad():
            for layer in par_atom.torch_module.layers:
                layer.weight.data *= decay_factor
                layer.bias.data *= decay_factor

        positions = find_unique_relative(network, PositionsNode)
        species = find_unique_relative(network, SpeciesNode)

        return par_atom.main_output, positions, species, single_particle_density_matrix

    parent_expander.assertlen(4)
    parent_expander.get_main_outputs()
    parent_expander.require_idx_states(IdxType.Atoms, None, None, None)

    def __init__(self, name, parents, seqm_parameters, decay_factor=1.0e-2, module="auto", **kwargs):
        parents = self.expand_parents(parents, seqm_parameters=seqm_parameters, decay_factor=decay_factor, **kwargs)
        self.module_kwargs = dict(seqm_parameters=seqm_parameters)
        super().__init__(name, parents, module=module, **kwargs)


class SEQM_One_AllNode(SEQM_One_EnergyNode):
    input_names = "par_atom", "Positions", "Species", "single_particle_density_matrix"
    output_names = (
        "mol_energy",
        "Etot_m_Eiso",
        "orbital_energies",
        "electric_energy",
        "nuclear_energy",
        "isolated_atom_energy",
        "atomic_charge",
    )
    main_output_name = "Etot_m_Eiso"
    output_index_states = (IdxType.Systems,) * len(output_names)
    auto_module_class = SEQM_One_All
