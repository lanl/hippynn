import pytest
import torch

from hippynn.graphs import GraphModule, inputs, physics
from hippynn.graphs.indextypes import IdxType
from hippynn.graphs.nodes.base import InputNode
from hippynn.graphs.nodes.indexers import acquire_encoding_padding
from hippynn.graphs.nodes.tags import Charges


class ChargesInput(Charges, InputNode):
    index_state = IdxType.SysAtom


@pytest.mark.filterwarnings("ignore:Boundary conditions not specified")
def test_coulomb_energy_builds_pair_finder():
    species = inputs.SpeciesNode(db_name="Z")
    positions = inputs.PositionsNode(db_name="R")
    charges = ChargesInput(db_name="Q")
    acquire_encoding_padding(species, species_set=[0, 1])
    energy = physics.CoulombEnergyNode("coulomb", (charges, positions, species), energy_conversion_factor=1.0)

    model = GraphModule([species, positions, charges], [energy.system_energies])
    coordinates = torch.tensor([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]])
    (result,) = model(torch.tensor([[1, 1]]), coordinates, torch.tensor([[[1.0], [-1.0]]]))
    torch.testing.assert_close(result, torch.tensor([[-0.5]]))
