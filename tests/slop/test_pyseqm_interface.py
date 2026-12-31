import os

import pytest
import torch

seqm = pytest.importorskip("seqm")

from hippynn.graphs import GraphModule, inputs, networks, physics
from hippynn.interfaces.pyseqm_interface import callback, seqm_nodes, seqm_one  # callback: must be importable
from hippynn.interfaces.pyseqm_interface.mlseqm import MLSEQM_Node
from hippynn.interfaces.pyseqm_interface.seqm_modules import pack_par

NETWORK_PARAMETERS = {
    "possible_species": [0, 1, 6, 7, 8],
    "n_features": 8,
    "n_sensitivities": 8,
    "dist_soft_min": 0.8,
    "dist_soft_max": 4.0,
    "dist_hard_max": 5.0,
    "n_interaction_layers": 1,
    "n_atom_layers": 1,
}

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(autouse=True)
def double_precision():
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(default)


def seqm_parameters(**kwargs):
    return {
        "method": "PM3",
        "scf_eps": 1e-9,
        "scf_converger": [2, 0.0],
        "sp2": [False, 1e-5],
        "elements": [0, 1, 6, 7, 8],
        "learned": ["U_ss", "U_pp", "zeta_s", "beta_s", "g_ss"],
        "parameter_file_dir": os.path.join(os.path.dirname(seqm.__file__), "params") + os.sep,
        "pair_outer_cutoff": 1e10,
        **kwargs,
    }


def molecules():
    """Formaldehyde and water, with one blank atom."""
    species = torch.tensor([[8, 6, 1, 1], [8, 1, 1, 0]])
    formaldehyde = [[0.0, 0.0, 0.0], [1.22, 0.0, 0.0], [1.82, 0.94, 0.0], [1.82, -0.94, 0.1]]
    water = [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0], [0.0, 0.0, 0.0]]
    return species, torch.tensor([formaldehyde, water], requires_grad=True)


def make_nodes(node_class, *extra_parents, **kwargs):
    torch.manual_seed(0)
    species, positions = inputs.SpeciesNode(db_name="Z"), inputs.PositionsNode(db_name="R")
    network = networks.Hipnn("HIPNN", (species, positions), module_kwargs=NETWORK_PARAMETERS)
    parents = (network, *extra_parents) if extra_parents else network
    return species, positions, node_class("SEQM", parents, seqm_parameters(**kwargs))


@pytest.mark.parametrize(
    "node_class, options",
    [
        (seqm_nodes.SEQM_EnergyNode, {}),
        (seqm_nodes.SEQM_AllNode, {"scf_backward": 1}),
        (seqm_nodes.SEQM_AllNode, {"scf_backward": 2, "scf_converger": [1, 0.0]}),
    ],
)
def test_forces(node_class, options):
    species, positions, energy = make_nodes(node_class, **options)
    force = physics.GradientNode("force", (energy.mol_energy, positions), sign=-1)
    graph = GraphModule([species, positions], [energy.mol_energy, force])
    Z, R = molecules()
    F = graph(Z, R)[1]

    direction = torch.randn_like(R) * (Z > 0).unsqueeze(-1)
    step = 1e-4 * direction
    plus, minus = (graph(Z, (R + s).detach().requires_grad_(True))[0].sum() for s in (step, -step))
    assert torch.allclose((F * direction).sum(), -(plus - minus) / 2e-4, rtol=1e-4)


def test_matches_pyseqm():
    from seqm.basics import Energy
    from seqm.Molecule import Molecule
    from seqm.seqm_functions.constants import Constants

    species, positions, node = make_nodes(seqm_nodes.SEQM_AllNode, scf_backward=1)
    graph = GraphModule([species, positions], [node.mol_energy, node.Etot_m_Eiso, node.atomic_charge, node.parents[0]])
    Z, R = molecules()
    energy, energy_minus_isolated, charge, network_output = graph(Z, R)

    learned = pack_par(node.torch_module, Z, network_output)
    parameters = seqm_parameters(scf_backward=1, Hf_flag=False)
    molecule = Molecule(Constants(), parameters, R.detach().clone(), Z, learned_parameters=learned)
    expected = Energy(parameters)(molecule, learned_parameters=learned, all_terms=True)
    assert torch.allclose(energy.flatten(), expected[1])
    assert torch.allclose(energy_minus_isolated.flatten(), expected[0])
    assert torch.allclose(charge.sum(dim=1), torch.zeros(2), atol=1e-8)


@pytest.mark.parametrize("node_class", [seqm_one.SEQM_One_EnergyNode, seqm_one.SEQM_One_AllNode])
def test_given_density_matrix(node_class):
    """At the converged density matrix, a single evaluation gives the converged energy."""
    species, positions, node = make_nodes(seqm_nodes.SEQM_AllNode, scf_backward=1)
    Z, R = molecules()
    expected, density = GraphModule([species, positions], [node.mol_energy, node.single_particle_density_matrix])(Z, R)

    density_node = seqm_one.DensityMatrixNode("P")
    species, positions, node = make_nodes(node_class, density_node, scf_backward=1)
    graph = GraphModule([species, positions, density_node], list(node.children))
    assert torch.allclose(graph(Z, R, density.detach())[0], expected)


def test_mlseqm(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # The module writes its initial parameters to the current directory.
    species, positions = inputs.SpeciesNode(db_name="Z"), inputs.PositionsNode(db_name="R")
    node = MLSEQM_Node("MLSEQM", (positions, species), seqm_parameters(scf_backward=1))
    energy = GraphModule([species, positions], [node.mol_energy])(*molecules())[0]
    energy.sum().backward()
    assert energy.isfinite().all() and node.torch_module.p.grad.abs().max() > 0
