"""
Tests of the PYSEQM interface. They are skipped if PYSEQM isn't installed.
"""
from pathlib import Path

import pytest
import torch

from hippynn.databases import Database
from hippynn.experiment import SetupParams, load_checkpoint, setup_training, train_model
from hippynn.experiment.assembly import assemble_for_training
from hippynn.graphs import GraphModule, inputs, loss, networks, physics

from conftest import ignore_sensitivity_warning, ignore_weights_only_warning

seqm = pytest.importorskip("seqm")

from hippynn.interfaces.pyseqm_interface.callback import save_and_stop_after
from hippynn.interfaces.pyseqm_interface.gen_par import gen_par
from hippynn.interfaces.pyseqm_interface.mlseqm import MLSEQM
from hippynn.interfaces.pyseqm_interface.seqm_modules import SEQM_All
from hippynn.interfaces.pyseqm_interface.seqm_nodes import SEQM_AllNode, SEQM_EnergyNode
from hippynn.interfaces.pyseqm_interface.seqm_one import SEQM_One_All

# Formaldehyde and water, away from their equilibrium geometries
SPECIES = torch.tensor([[8, 6, 1, 1], [8, 1, 1, 0]])
POSITIONS = [
    [[0.0, 0.0, 0.0], [1.22, 0.01, 0.02], [1.82, 0.94, 0.0], [1.80, -0.93, 0.05]],
    [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0], [0.0, 0.0, 0.0]],
]


@pytest.fixture(autouse=True)
def double_precision():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    yield
    torch.set_default_dtype(torch.float32)


@pytest.fixture
def positions():
    return torch.tensor(POSITIONS)


def seqm_parameters(**kwargs):
    return {
        "method": "AM1",
        "scf_eps": 1e-9,
        "scf_backward_eps": 1e-9,
        "scf_converger": [1, 0.0],
        "sp2": [False, 1e-5],
        "elements": [0, 1, 6, 8],
        "learned": ["U_ss", "zeta_s", "beta_p"],
        "parameter_file_dir": str(Path(seqm.__file__).parent / "params") + "/",
        "pair_outer_cutoff": 1e10,
        **kwargs,
    }


def seqm_node(node_class, parameters):
    """A PYSEQM node with parameters from a small network, and the graph's input nodes."""
    input_nodes = inputs.SpeciesNode(db_name="Z"), inputs.PositionsNode(db_name="R")
    network = networks.Hipnn(
        "HIPNN",
        input_nodes,
        module_kwargs=dict(
            possible_species=[0, 1, 6, 8],
            n_features=8,
            n_sensitivities=8,
            dist_soft_min=0.7,
            dist_soft_max=4.0,
            dist_hard_max=5.0,
            n_interaction_layers=1,
            n_atom_layers=1,
        ),
    )
    return node_class("SEQM_Energy", network, parameters), input_nodes


def test_mlseqm_matches_earlier_version_of_pyseqm(positions, temporary_directory):
    """Reference values are from PYSEQM b768f55 (February 2023), with the interface written for it."""
    model = MLSEQM(seqm_parameters(scf_backward=1, eig=True))
    outputs = dict(zip(["mol_energy", "Etot_m_Eiso", "orbital_energies"], model(positions, SPECIES)))
    expected_energy = torch.tensor([[-475.579689537], [-348.561773381]])
    torch.testing.assert_close(outputs["mol_energy"], expected_energy, rtol=0, atol=1e-6)
    homo_lumo = outputs["orbital_energies"][[0, 0, 1, 1], [5, 6, 3, 4]]
    expected_homo_lumo = torch.tensor([-10.775153873, 0.831275110, -12.458623377, 4.397150816])
    torch.testing.assert_close(homo_lumo, expected_homo_lumo, rtol=0, atol=1e-6)


@ignore_sensitivity_warning
@pytest.mark.parametrize("node_class, scf_backward", [(SEQM_EnergyNode, 0), (SEQM_AllNode, 1), (SEQM_AllNode, 2)])
def test_forces_include_the_geometry_and_the_network(positions, node_class, scf_backward):
    """The energy depends on the positions directly, and through the parameters from the network."""
    node, input_nodes = seqm_node(node_class, seqm_parameters(scf_backward=scf_backward))
    model = GraphModule(input_nodes, [node.mol_energy, node.Etot_m_Eiso])
    positions.requires_grad_()
    assert torch.autograd.gradcheck(lambda r: model(SPECIES, r), positions, eps=1e-4, atol=1e-5, fast_mode=True)


def test_one_step_at_the_converged_density_matches_scf(positions):
    par_atom = 1e-3 * torch.randn(7, 3)
    results = []
    density = ()
    for module_class in SEQM_All, SEQM_One_All:
        r = positions.clone().requires_grad_()
        outputs = module_class(seqm_parameters(scf_backward=1))(par_atom, r, SPECIES, *density)
        if not density:
            density = (outputs[3].detach(),)
            outputs = outputs[:3] + outputs[4:7] + outputs[9:]  # SEQM_One_All returns these.
        results.append([*outputs, torch.autograd.grad(outputs[0].sum(), r)[0]])
    torch.testing.assert_close(results[1], results[0], rtol=0, atol=1e-6)


def test_atomic_charges_with_uhf(positions):
    restricted, unrestricted = (
        SEQM_All(seqm_parameters(UHF=uhf))(torch.zeros(7, 3), positions, SPECIES)[-1] for uhf in (False, True)
    )
    torch.testing.assert_close(unrestricted, restricted, rtol=0, atol=1e-5)
    torch.testing.assert_close(restricted.sum(dim=1), torch.zeros(2), rtol=0, atol=1e-9)
    assert (restricted[:, 0] < -0.1).all()  # oxygen


@ignore_sensitivity_warning
@ignore_weights_only_warning
def test_trained_model_provides_parameters_for_pyseqm(positions, temporary_directory):
    """Train, stop and save from the callback, and use the parameters from the saved model in PYSEQM."""
    from seqm.basics import Force
    from seqm.Molecule import Molecule
    from seqm.seqm_functions.constants import Constants

    node, _ = seqm_node(SEQM_EnergyNode, seqm_parameters())
    node.Etot_m_Eiso.db_name = "T"
    mse = loss.MSELoss.of_node(node.Etot_m_Eiso)
    training_modules, db_info = assemble_for_training(mse, {"MSE": mse})
    arrays = {"Z": SPECIES, "R": positions, "T": torch.tensor([[-16.0], [-10.0]])}
    arrays = {name: torch.cat([array] * 5) for name, array in arrays.items()}
    database = Database(arrays, seed=0, test_size=0.2, valid_size=0.2, quiet=True, **db_info)
    setup_params = SetupParams(
        batch_size=2, max_epochs=3, stopping_key="MSE", learning_rate=1e-3, device="cpu", fraction_train_eval=1.0
    )
    training_modules, controller, metrics = setup_training(training_modules, setup_params)
    stop = save_and_stop_after(training_modules, controller, metrics, queue_time=[0, 0, 0, 0])
    train_model(training_modules, database, controller, metrics, callbacks=[stop], batch_callbacks=None)
    assert controller.current_epoch == 1

    model = load_checkpoint("experiment_structure.pt", "last_checkpoint.pt")["training_modules"].model
    energy = model.unique_node_from_name("SEQM_Energy").Etot_m_Eiso
    z, r = model.unique_node_from_name("Z"), model.unique_node_from_name("R")
    force_model = GraphModule([z, r], [physics.GradientNode("F", (energy, r), sign=-1)])
    (expected,) = force_model(SPECIES, positions.clone().requires_grad_())

    parameters = seqm_parameters()
    learned_parameters = gen_par("experiment_structure.pt", "last_checkpoint.pt", device="cpu")
    molecule = Molecule(Constants(), parameters, positions, SPECIES, learned_parameters=learned_parameters)
    force = Force(parameters)(molecule, learned_parameters=learned_parameters)[0]
    torch.testing.assert_close(force, expected.detach(), rtol=0, atol=1e-5)
