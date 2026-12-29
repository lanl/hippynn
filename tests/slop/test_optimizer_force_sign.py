import pytest
import torch

from hippynn.graphs import GraphModule, inputs, networks, physics, targets

pytest.importorskip("ase")
from hippynn.optimizer import FIRE, Optimizer


@pytest.mark.filterwarnings("ignore:.*underneath sensitivity range*.")
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("force_key", [None, "db_name", "node"])
def test_energy_decreases(sign, force_key, network_parameters):
    torch.manual_seed(0)
    species = inputs.SpeciesNode(db_name="Z")
    positions = inputs.PositionsNode(db_name="R")
    network = networks.Hipnn("network", (species, positions), module_kwargs=network_parameters)
    energy = targets.HEnergyNode("energy", network, db_name="E").system_energy
    gradient = physics.GradientNode("gradient", (energy, positions), sign=sign, db_name="G")
    model = GraphModule([species, positions], [energy, gradient])

    force_key = {None: None, "db_name": "G", "node": gradient}[force_key]
    optimizer = Optimizer(model, algorithm=FIRE(max_steps=20), device="cpu", force_key=force_key)
    numbers = torch.ones(2, 4, dtype=torch.long)
    coordinates = 3 * torch.rand(2, 4, 3)
    initial = model(numbers, coordinates.clone().requires_grad_())[0]
    _, outputs = optimizer(numbers, coordinates)
    assert (outputs["E"] < initial).all()
