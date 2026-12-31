import copy
import math

import pytest
import torch

from hippynn.graphs import GraphModule, IdxType, inputs, networks, physics
from hippynn.layers.physics import ChEQ, cheq_constants

from conftest import ignore_sensitivity_warning

pytestmark = ignore_sensitivity_warning

EV = {"energy": "eV", "length": "Angstrom"}
KCAL = {"energy": "kcal/mol", "length": "Angstrom"}
ATOMIC = {"energy": "Hartree", "length": "Bohr"}
SIZES = {"eV": 1.0, "kcal/mol": 1 / 23.0609, "Hartree": 27.211386245988, "Angstrom": 1.0, "Bohr": 0.529177210903}


@pytest.fixture(autouse=True)
def double_precision():
    original = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    yield
    torch.set_default_dtype(original)


@pytest.fixture
def system():
    """Water, with a padding atom, and ammonia. Positions are in Angstrom."""
    species = torch.tensor([[8, 1, 1, 0], [7, 1, 1, 1]])
    water = [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0], [0.0, 0.0, 0.0]]
    ammonia = [[0.0, 0.0, 0.1], [0.94, 0.0, -0.27], [-0.47, 0.81, -0.27], [-0.47, -0.81, -0.27]]
    U = torch.tensor([0.3, -0.2, -0.25, 0.1, -0.6, -0.4, 0.9]).unsqueeze(1)
    chi = torch.tensor([0.8, -0.5, -0.45, 0.4, -0.3, -0.2, -0.35]).unsqueeze(1)
    return species, torch.tensor([water, ammonia]), U, chi


def compute(layer, species, positions, U, chi):
    positions = positions.clone().requires_grad_()
    charge, energy, dipole, U, chi = layer(species, positions, U, chi)
    (gradient,) = torch.autograd.grad(energy.sum(), positions)
    return {"charge": charge, "energy": energy, "dipole": dipole, "U": U, "chi": chi, "gradient": gradient}


# From the version with fixed constants in eV and Angstrom.
REFERENCE = {
    "charge": [
        [-1.6496063441101534, 0.8424201722084608, 0.8071861719016928, 0.0],
        [-1.3863910097090355, 0.5534859873762351, 0.4141542692432575, 0.4187507530895427],
    ],
    "energy": [[-3.6504942542652152], [-1.8211932367659691]],
    "dipole": [
        [0.6149986840637161, 0.7506831398685744, 0.0],
        [0.1288114676372449, -0.0037231519154911, -0.5129646735923432],
    ],
}


def test_reference(system):
    result = compute(ChEQ(), *system)
    for name, expected in REFERENCE.items():
        torch.testing.assert_close(result[name], torch.tensor(expected), rtol=1e-12, atol=1e-13)
    energy = compute(ChEQ(units=KCAL), *system)["energy"]
    torch.testing.assert_close(energy, 23.0609 * torch.tensor(REFERENCE["energy"]), rtol=1e-12, atol=0)


@pytest.mark.parametrize("units", [KCAL, ATOMIC, {"energy": 3.7e-3, "length": 41.0}, {"energy": 250.0, "length": 0.02}])
def test_units(units, system):
    species, positions, U, chi = system
    energy, length = (SIZES.get(units[k], units[k]) for k in ("energy", "length"))
    expected = compute(ChEQ(units=EV), *system)
    result = compute(ChEQ(units=units), species, positions / length, U, chi)
    sizes = {"charge": 1.0, "dipole": length, "gradient": energy / length}
    for name, value in result.items():
        torch.testing.assert_close(value * sizes.get(name, energy), expected[name], rtol=1e-10, atol=1e-11)


def test_two_atoms():
    # For equal U, the interaction is that of two equal exponential charge distributions.
    distance, k = 1.3, 14.3996454784
    constants = dict(energy_conversion_factor=k, chi_range=(2.0, 10.0), hubbard_range=(8.0, 16.0), taylor_threshold=0.2)
    chi1, chi2, U = 6 + 4 * math.tanh(0.5), 6 + 4 * math.tanh(-0.3), 12 + 4 * math.tanh(0.2)
    x = 16 * U / (5 * k) * distance
    J = k / distance * (1 - math.exp(-x) * (1 + 11 * x / 16 + 3 * x**2 / 16 + x**3 / 48))
    q = (chi2 - chi1) / (2 * U - 2 * J)

    positions = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, distance]]])
    inputs = torch.full((2, 1), 0.2), torch.tensor([[0.5], [-0.3]])
    result = compute(ChEQ(**constants), torch.tensor([[1, 1]]), positions, *inputs)
    torch.testing.assert_close(result["charge"], torch.tensor([[q, -q]]))
    torch.testing.assert_close(result["energy"], torch.tensor([[(U - J) * q**2 + (chi1 - chi2) * q]]))
    torch.testing.assert_close(result["dipole"], torch.tensor([[0.0, 0.0, -q * distance]]))


def test_padding(system):
    species, positions, U, chi = system
    expected = compute(ChEQ(), *system)
    # Different positions for the padding, and more of it.
    positions = torch.cat([positions, torch.zeros(2, 2, 3)], dim=1)
    positions[0, 3:] = 0.3
    padded = compute(ChEQ(), torch.cat([species, torch.zeros(2, 2, dtype=torch.int64)], dim=1), positions, U, chi)
    single = compute(ChEQ(), species[:1, :3], positions[:1, :3], U[:3], chi[:3])
    for name in expected:
        per_atom = name not in ("energy", "dipole")
        torch.testing.assert_close(padded[name][:, :4] if per_atom else padded[name], expected[name])
        torch.testing.assert_close(single[name][0], expected[name][0, :3])
        if per_atom:
            assert not padded[name][0, 3:].any()


@pytest.mark.parametrize("units", [EV, ATOMIC])
def test_derivatives(units, system):
    species, positions, U, chi = system
    layer = ChEQ(units=units)

    def energy(*args):
        return layer(species, *args)[1]

    args = [x.clone().requires_grad_() for x in (positions, U, chi)]
    assert torch.autograd.gradcheck(energy, args)
    assert torch.autograd.gradgradcheck(energy, args)


def test_single_precision(system):
    species, *values = system
    result = compute(ChEQ(), species, *(x.to(torch.float32) for x in values))
    for name, expected in compute(ChEQ(), *system).items():
        assert result[name].dtype == torch.float32
        torch.testing.assert_close(result[name], expected.to(torch.float32), rtol=1e-4, atol=1e-4)


def make_model(units, **kwargs):
    nodes = [inputs.SpeciesNode(db_name="Z"), inputs.PositionsNode(db_name="R")]
    network_params = {
        "possible_species": [0, 1, 7, 8],
        "n_features": 5,
        "n_sensitivities": 4,
        "dist_soft_min": 0.8,
        "dist_soft_max": 4.0,
        "dist_hard_max": 5.0,
        "n_interaction_layers": 1,
        "n_atom_layers": 1,
    }
    network = networks.Hipnn("network", nodes, module_kwargs=network_params)
    cheq = physics.ChEQNode("cheq", (network,), units=units, **kwargs)
    return cheq, GraphModule(nodes, [cheq.coul_energy, cheq.charge, cheq.dipole])


def test_node():
    cheq, _ = make_model(KCAL, module_kwargs={"chi_range": (1.0, 2.0)})
    assert cheq.torch_module.chi_range == (1.0, 2.0)
    assert cheq.main_output is cheq.charge and cheq.charge.index_state == IdxType.SysAtom


@pytest.mark.parametrize("units", [EV, KCAL, ATOMIC])
def test_save_and_load(units, system, temporary_directory):
    pytest.importorskip("cattrs")
    from hippynn.serializer import loadgraph, savegraph

    _, model = make_model(units)
    savegraph(model, "model.pt")
    for expected, loaded in zip(model(*system[:2]), loadgraph("model.pt")(*system[:2])):
        torch.testing.assert_close(loaded, expected)
    copy.deepcopy(model)


@pytest.mark.parametrize("energy_scale", [1.0, 23.0609, 27.211386245988])
def test_older_saved_layer(system, energy_scale):
    # These layers stored the size of their energy unit, and none of the constants.
    state = {k: v for k, v in vars(ChEQ()).items() if k not in cheq_constants()}
    layer = ChEQ.__new__(ChEQ)
    layer.__setstate__(state | {"energy_scale": energy_scale})
    charge, energy, dipole, *_ = layer(*system)
    expected_charge, expected_energy, expected_dipole, *_ = ChEQ(EV)(*system)
    torch.testing.assert_close(charge, expected_charge)
    torch.testing.assert_close(energy, energy_scale * expected_energy)
    torch.testing.assert_close(dipole, expected_dipole)
