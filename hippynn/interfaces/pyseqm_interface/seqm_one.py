import torch
from seqm.seqm_functions.fock import fock
from seqm.seqm_functions.hcore import hcore
from seqm.seqm_functions.diag import sym_eig_trunc
from seqm.basics import Hamiltonian, Energy


class Hamiltonian_One(Hamiltonian):
    def __init__(self, seqm_parameters):
        super().__init__(seqm_parameters)

    def forward(self, molecule, themethod, P0=None):
        if molecule.has_d:
            raise NotImplementedError("Evaluating a given density matrix is not implemented with d orbitals")

        parameters = molecule.parameters
        M, w, rho0xi, rho0xj, riXH, ri = hcore(molecule)
        F = fock(
            molecule.nmol,
            molecule.molsize,
            P0,
            M,
            molecule.maskd,
            molecule.mask,
            molecule.idxi,
            molecule.idxj,
            w,
            W=None,  # Only used with d orbitals, like the exponents and F0SD, G2SD below.
            gss=parameters["g_ss"],
            gpp=parameters["g_pp"],
            gsp=parameters["g_sp"],
            gp2=parameters["g_p2"],
            hsp=parameters["h_sp"],
            has_d=False,
            zetas=None,
            zetap=None,
            zetad=None,
            Z=molecule.Z,
            F0SD=None,
            G2SD=None,
        )
        n_orbitals = 4 * molecule.molsize
        Hcore = (
            M.reshape(molecule.nmol, molecule.molsize, molecule.molsize, 4, 4)
            .transpose(2, 3)
            .reshape(molecule.nmol, n_orbitals, n_orbitals)
        )
        if self.eig:
            e, v = sym_eig_trunc(F, molecule.nHeavy, molecule.nHydro, molecule.nocc, eig_only=True)
        else:
            e, v = None, None
        charge, notconverged = None, None
        return F, e, P0, Hcore, w, charge, rho0xi, rho0xj, riXH, ri, notconverged, v


class Energy_One(Energy):
    def __init__(self, seqm_parameters):
        super().__init__(seqm_parameters)
        self.hamiltonian = Hamiltonian_One(seqm_parameters)


from hippynn.interfaces.pyseqm_interface.seqm_modules import SEQM_Energy, SEQM_All, make_molecule, pack_par


class SEQM_One_Energy(SEQM_Energy):
    def __init__(self, seqm_parameters):
        super().__init__(seqm_parameters)
        self.energy = Energy_One(seqm_parameters)

    def forward(self, par_atom, coordinates, species, single_particle_density_matrix):
        learned_parameters = pack_par(self, species, par_atom)
        molecule = make_molecule(self.energy, self.const, coordinates, species, learned_parameters)

        Etot_m_Eiso, Etot = self.energy(
            molecule,
            learned_parameters=learned_parameters,
            all_terms=True,
            P0=single_particle_density_matrix,
        )[:2]
        return Etot.reshape(-1, 1), Etot_m_Eiso.reshape(-1, 1)


class SEQM_One_All(SEQM_All):
    def __init__(self, seqm_parameters):
        super().__init__(seqm_parameters)
        self.energy = Energy_One(seqm_parameters)

    def forward(self, par_atom, coordinates, species, single_particle_density_matrix):
        learned_parameters = pack_par(self, species, par_atom)
        molecule = make_molecule(self.energy, self.const, coordinates, species, learned_parameters)

        Etot_m_Eiso, Etot, Eelec, Enuc, Eiso, EnucAB, e_gap, e, P, charge, notconverged = self.energy(
            molecule,
            learned_parameters=learned_parameters,
            all_terms=True,
            P0=single_particle_density_matrix,
        )

        n_systems, n_atom = species.shape
        atomic_charge = self.const.tore[species] - P.diagonal(dim1=1, dim2=2).reshape(n_systems, n_atom, -1).sum(dim=2)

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
