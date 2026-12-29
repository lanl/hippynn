import pytest
import torch

from hippynn.experiment import check_up
from hippynn.graphs import IdxType, find_unique_relative, inputs, networks, targets
from hippynn.graphs.nodes.base import AutoModule, SingleNode

BOTH = {"rotate", "reflect", "translate", "renumber", "blanks", "batch", "forces"}


def make(network_parameters, periodic, network_class=networks.Hipnn):
    generator = torch.Generator().manual_seed(0)
    species = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 0, 0]])
    data = {"Z": species, "R": 3 * torch.rand(3, 4, 3, generator=generator)}
    parents = [inputs.SpeciesNode(db_name="Z"), inputs.PositionsNode(db_name="R")]
    if periodic:
        parents.append(inputs.CellNode(db_name="C"))
        data["C"] = 4 * torch.eye(3).expand(3, 3, 3) + 0.3 * torch.rand(3, 3, 3, generator=generator)
    kwargs = network_parameters | {
        "dist_soft_min": 0.8,
        "dist_soft_max": 3.0,
        "dist_hard_max": 3.5,
        "n_interaction_layers": 2,
    }
    torch.manual_seed(0)
    network = network_class("network", parents, periodic=periodic, module_kwargs=kwargs)
    return targets.HEnergyNode("energy", network), data


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("network_class", [networks.Hipnn, networks.HipnnVec, networks.HipnnQuad])
@pytest.mark.filterwarnings("error:.*does not obey")
def test_networks_pass(network_parameters, periodic, network_class):
    energy, data = make(network_parameters, periodic, network_class)
    before = {k: v.clone() for k, v in energy.torch_module.state_dict().items()}
    errors = check_up(energy, data)
    assert set(errors) == BOTH | ({"images", "supercell"} if periodic else {"separate"})
    # The model itself is not changed, or moved to double precision
    for k, v in energy.torch_module.state_dict().items():
        assert v.dtype == before[k].dtype and torch.equal(v, before[k])


class Broken(torch.nn.Module):
    def __init__(self, law):
        super().__init__()
        self.law = law

    def forward(self, energy, species, positions):
        real = (species != 0).to(positions.dtype)
        n_atoms = real.sum(1, keepdim=True)
        center = (positions * real[..., None]).sum(1) / n_atoms
        inside = (positions - center[:, None]) * real[..., None]
        extra = {
            "rotate": inside[:, :, :1].square().sum(1),
            "reflect": torch.linalg.det(inside[:, :3])[:, None],
            "translate": center[:, :1],
            "renumber": inside[:, 0].square().sum(1, keepdim=True),
            "blanks": (real * torch.arange(real.shape[1]).to(real)).sum(1, keepdim=True),
            "batch": energy.mean(0, keepdim=True).expand_as(energy),
            "forces": 1e-3 * (energy.detach() - energy),
            "separate": n_atoms**2,
        }
        return energy + extra[self.law]


class BrokenNode(AutoModule, SingleNode):
    input_names = "energy", "species", "positions"
    auto_module_class = Broken
    index_state = IdxType.Systems

    def __init__(self, name, parents, law, module="auto"):
        self.module_kwargs = {"law": law}
        super().__init__(name, parents, module=module)


@pytest.mark.parametrize("law", ["rotate", "reflect", "translate", "renumber", "blanks", "batch", "forces", "separate"])
def test_broken_law_is_found(network_parameters, law):
    energy, data = make(network_parameters, periodic=False)
    species, positions = [find_unique_relative(energy, kind) for kind in (inputs.SpeciesNode, inputs.PositionsNode)]
    broken = BrokenNode("broken", (energy.mol_energy, species, positions), law)
    with pytest.warns(UserWarning, match=f"broken does not obey '{law}'"):
        check_up(broken, data)


def test_periodic_laws_are_checked(network_parameters):
    # A periodic system with an open pair finder misses the pairs across the boundary, and pairs depend on the image.
    energy, data = make(network_parameters, periodic=False)
    cell = inputs.CellNode(db_name="C")
    data["C"] = 4 * torch.eye(3).expand(3, 3, 3)

    class IgnoreCell(torch.nn.Module):
        def forward(self, energy, cell):
            return energy + 0 * cell[:, :1, 0]

    class IgnoreCellNode(AutoModule, SingleNode):
        input_names = "energy", "cell"
        auto_module_class = IgnoreCell
        index_state = IdxType.Systems

    with pytest.warns(UserWarning) as record:
        check_up(IgnoreCellNode("open", (energy.mol_energy, cell)), data)
    messages = " ".join(str(r.message) for r in record)
    assert "'images'" in messages and "'supercell'" in messages and "'rotate'" not in messages


def test_database(energy_node, example_database):
    assert "supercell" in check_up(energy_node, example_database, n_systems=2)
    example_database.make_trainvalidtest_split(test_size=0.2, valid_size=0.2)
    assert "supercell" in check_up(energy_node, example_database, n_systems=2)
    with pytest.raises(ValueError, match="energy for each system"):
        check_up(energy_node.atom_energies, example_database)
