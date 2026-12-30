"""
Tests of the ASE calculator.
"""
import ase
import ase.units
import numpy as np
import pytest
import torch
from ase.calculators.fd import calculate_numerical_forces

from hippynn.graphs import excited, inputs, networks, targets
from hippynn.interfaces.ase_interface import HippynnCalculator

from conftest import ignore_sensitivity_warning


def scaled_energy_node(length, n_target=1):
    """A HIPNN energy with a 3 angstrom cutoff, in a length unit of ``length`` angstroms."""
    torch.manual_seed(0)
    species = inputs.SpeciesNode(db_name="Z")
    positions = inputs.PositionsNode(db_name="R")
    network = networks.Hipnn(
        "HIPNN",
        (species, positions),
        module_kwargs=dict(
            possible_species=[0, 1, 8],
            n_features=8,
            n_sensitivities=8,
            dist_soft_min=0.8 / length,
            dist_soft_max=2.6 / length,
            dist_hard_max=3.0 / length,
            n_interaction_layers=1,
            n_atom_layers=1,
        ),
    )
    return targets.HEnergyNode("E", network, module_kwargs={"n_target": n_target})


def example_atoms(pbc):
    """40 jittered H and O atoms in an 8.8 angstrom cubic cell."""
    rng = np.random.default_rng(0)
    axis = np.arange(1.1, 8.8, 2.2)
    sites = np.array([(x, y, z) for x in axis for y in axis for z in axis])[:40]
    return ase.Atoms(
        [8 if i % 3 == 0 else 1 for i in range(40)],
        positions=sites + rng.uniform(-0.3, 0.3, sites.shape),
        cell=[8.8] * 3,
        pbc=pbc,
    )


@ignore_sensitivity_warning
@pytest.mark.parametrize("pbc", [False, True], ids=["open", "periodic"])
@pytest.mark.parametrize("length", [ase.units.Bohr, ase.units.nm], ids=["Bohr", "nm"])
def test_ase_calculator_converts_distances_with_dist_unit(length, pbc):
    atoms = example_atoms(pbc)
    # The same atoms in the model's own unit, for which no distance conversion is needed.
    model_atoms = atoms.copy()
    model_atoms.set_cell(atoms.cell / length, scale_atoms=True)

    energy = scaled_energy_node(length)
    atoms.calc = HippynnCalculator(energy, en_unit=1.0, dist_unit=length)
    model_atoms.calc = HippynnCalculator(energy, en_unit=1.0, dist_unit=1.0)

    assert atoms.get_potential_energy() == pytest.approx(model_atoms.get_potential_energy(), rel=1e-5)
    np.testing.assert_allclose(atoms.get_forces(), model_atoms.get_forces() / length, rtol=1e-4, atol=1e-6)
    if pbc:
        np.testing.assert_allclose(atoms.get_stress(), model_atoms.get_stress() / length**3, rtol=1e-4, atol=1e-8)


@pytest.mark.parametrize("dist_unit", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
def test_ase_calculator_rejects_a_dist_unit_that_is_not_positive_and_finite(energy_node, dist_unit):
    with pytest.raises(ValueError, match="must be a positive, finite number"):
        HippynnCalculator(energy_node, dist_unit=dist_unit)


def test_build_ase_interface(energy_node):
    HippynnCalculator(energy_node)


@ignore_sensitivity_warning
def test_ase_calculator_selects_a_state():
    atoms = example_atoms(pbc=True)
    energies = scaled_energy_node(1.0, n_target=3)

    atoms.calc = HippynnCalculator(energies)
    with pytest.raises(ValueError, match="more than one target"):
        atoms.get_potential_energy()

    energy = excited.StateEnergyNode("E1", energies, state=1)
    atoms.calc = HippynnCalculator(energy, en_unit=1.0, extra_properties={"states": energies.main_output})
    atoms.calc.to(torch.float64)
    assert atoms.get_potential_energy() == atoms.calc.results["states"][0, 1]
    numerical = calculate_numerical_forces(atoms, eps=1e-4, iatoms=[0])
    np.testing.assert_allclose(atoms.get_forces()[:1], numerical, rtol=1e-4, atol=1e-6)
