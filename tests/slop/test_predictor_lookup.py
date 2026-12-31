import pytest
import torch

from hippynn.graphs import Predictor, inputs, networks, targets


@pytest.fixture
def energy_predictor(network_parameters):
    species = inputs.SpeciesNode(db_name="Z")
    positions = inputs.PositionsNode(db_name="R")
    network = networks.Hipnn("HIPNN", (species, positions), module_kwargs=network_parameters)
    energy = targets.HEnergyNode("energy", network, db_name="E")
    predictor = Predictor([species, positions], [energy, energy.atom_energies])
    return energy, predictor


Z = torch.tensor([[1, 1, 1], [1, 1, 0]])
R = 3 * torch.eye(3).expand(2, 3, 3)


def test_outputs_are_found_by_requested_node(energy_predictor):
    energy, predictor = energy_predictor
    outputs = predictor(Z=Z, R=R)

    assert outputs[energy.atom_energies] is outputs["energy.atom_energies"]
    assert outputs[energy] is outputs["E"]
    assert outputs[energy.system_energy] is outputs["E"]


def test_single_prediction_has_no_batch_axis(energy_predictor):
    energy, predictor = energy_predictor
    batch = predictor(Z=Z, R=R)
    single = predictor(Z=Z[0], R=R[0], single_prediction=True)

    torch.testing.assert_close(single[energy.system_energy], batch[energy.system_energy][0])
    torch.testing.assert_close(single[energy.atom_energies], batch[energy.atom_energies][0])
