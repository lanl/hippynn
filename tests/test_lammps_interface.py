"""ML-IAP tests. Each runs with LAMMPS without and with KOKKOS, and skips the LAMMPS that isn't available."""
import sys
from importlib import import_module
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

import hippynn
from hippynn.graphs import GraphModule, inputs, physics

from conftest import ignore_sensitivity_warning, requires_cuda

# LAMMPS without KOKKOS has no feature exchange.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Lammps feature communication was requested but not available:UserWarning"
)

QUIET = ["-log", "none", "-screen", "none", "-nocite"]


@pytest.fixture(scope="module")
def interface_class():
    """Use the real base if available. Otherwise stub only the base import for these tests."""
    abc = "lammps.mliap.mliap_unified_abc"
    try:
        import_module(abc)
    except (ImportError, OSError):  # LAMMPS may be installed but unable to load libpython.
        stub = ModuleType(abc)
        stub.MLIAPUnified = object
        package = "hippynn.interfaces.lammps_interface"
        existing = set(sys.modules)
        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(sys.modules, abc, stub)
            from hippynn.interfaces.lammps_interface import MLIAPInterface
        # Keep the class importable for pickle round trips, then remove the test-only interface.
        try:
            yield MLIAPInterface
        finally:
            for name in set(sys.modules) - existing:
                if name == package or name.startswith(package + "."):
                    del sys.modules[name]
            del hippynn.interfaces.lammps_interface
    else:
        from hippynn.interfaces.lammps_interface import MLIAPInterface
        yield MLIAPInterface


# Oxygen first: element_types follow possible_species, not atomic number.
SPECIES = [0, 8, 1]
ELEMENTS = ["O", "H"]
WATER_Z = [8, 1, 1]
WATER_R = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
ISOLATED_BOX = 20.0  # Much larger than the cutoff, so the molecule doesn't see its periodic images.
HARD_CUTOFF = 3.0
N_INTERACTIONS = 2


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


@pytest.fixture
def network_parameters(network_parameters):
    """Distances that suit a water molecule, and two interaction layers, so LAMMPS has features to exchange."""
    return {
        **network_parameters,
        "possible_species": SPECIES,
        "dist_soft_min": 0.5,
        "dist_soft_max": 2.5,
        "dist_hard_max": HARD_CUTOFF,
        "n_interaction_layers": N_INTERACTIONS,
    }


def predict(energy, positions=WATER_R, box=ISOLATED_BOX, *atom_nodes):
    """Energy, forces and ``atom_nodes`` of the water molecule in a periodic cubic box, from the model itself."""
    species, coordinates, cell = (energy.find_unique_relative(node_type)
                                  for node_type in (inputs.SpeciesNode, inputs.PositionsNode, inputs.CellNode))
    forces = physics.GradientNode("F", (energy, coordinates), sign=-1)
    model = GraphModule([species, coordinates, cell], [energy.system_energy, forces, *atom_nodes])
    positions = torch.tensor(positions[None], dtype=torch.float32, requires_grad=True)
    total, force, *atom_values = model(torch.tensor([WATER_Z]), positions, box * torch.eye(3)[None])
    return total.item(), force.detach().numpy()[0], *(values.detach().numpy() for values in atom_values)


@pytest.fixture(scope="module")
def lammps(request):
    """LAMMPS that runs ML-IAP models from Python, ``"plain"`` or with ``"kokkos"``, shared by the module's tests.
    Tests choose with ``WITH_EACH_LAMMPS``.

    KOKKOS can only be started once in a process. The fixture is module-scoped, so pytest runs the tests of one
    parameter before those of the next, and the plain LAMMPS tests run first.
    """
    try:
        module = import_module("lammps")
        import_module("lammps.mliap")
        import_module("lammps.mliap.mliap_unified_abc")
    except (ImportError, OSError) as error:
        pytest.skip(f"LAMMPS ML-IAP unavailable: {error}")
    probe = module.lammps(cmdargs=QUIET)
    try:
        has_mliap = probe.has_style("pair", "mliap")
        kokkos_apis = probe.accelerator_config["KOKKOS"]["api"] if probe.has_package("KOKKOS") else []
    finally:
        probe.close()
    if not has_mliap:
        pytest.skip("this LAMMPS has no mliap pair style")

    if request.param == "plain":
        lmp = module.lammps(cmdargs=QUIET)
        module.mliap.activate_mliappy(lmp)
        yield SimpleNamespace(lmp=lmp, kokkos=False, load=module.mliap.load_unified, setup=[])
        lmp.close()
        return

    if not kokkos_apis or not hasattr(module.mliap, "activate_mliappy_kokkos"):
        pytest.skip("this LAMMPS has no KOKKOS ML-IAP coupling")
    on_gpu = bool({"cuda", "hip"} & set(kokkos_apis))
    if on_gpu and not torch.cuda.is_available():
        pytest.skip("this LAMMPS runs KOKKOS on a GPU, but torch has none")
    # Recent versions of LAMMPS don't take "neigh full" with "newton on". The pair style asks for a full list itself.
    device = ["g", "1"] if on_gpu else ["t", "1"]
    lmp = module.lammps(cmdargs=[*QUIET, "-k", "on", *device, "-sf", "kk", "-pk", "kokkos", "neigh", "half", "newton", "on"])
    module.mliap.activate_mliappy_kokkos(lmp)
    # clear resets these.
    setup = ["package kokkos neigh half newton on", "suffix kk"]
    yield SimpleNamespace(lmp=lmp, kokkos=True, load=module.mliap.load_unified_kokkos, setup=setup)
    lmp.close()
    lmp.lib.lammps_kokkos_finalize()  # lmp.finalize would also end the Python interpreter.


WITH_EACH_LAMMPS = pytest.mark.parametrize("lammps", ["plain", "kokkos"], indirect=True)


def lammps_results(lmp):
    """Energy, sum of the atom energies, and forces on the water from the last run, in LAMMPS units."""
    forces = np.array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3)[:len(WATER_Z)]
    return lmp.get_thermo("pe"), lmp.extract_variable("summed_atom_pe"), forces


def run_water(lammps, source, box, scale=1.0, periodic=False, ghostneigh=False, other_atom=False):
    """Run LAMMPS for no steps on the water molecule at ``WATER_R + 1`` in a cubic box ``box`` long, both in
    model units. ``scale`` is the model's distance unit in LAMMPS units. See ``lammps_results`` for the return value.

    ``ghostneigh`` gives ghost atoms their own neighbors, and a halo as long as all the interaction layers,
    so the model sees ghost atoms correctly without exchanging features.

    ``other_atom`` adds an atom that the model leaves out.
    """
    side = box * scale
    # As in LAMMPS' pair_mliap docs: interaction layers times the cutoff, plus the neighbor skin (2 in metal units).
    ghost_setup = [f"comm_modify cutoff {N_INTERACTIONS * HARD_CUTOFF * scale + 2.0}"] if ghostneigh else []
    mliap = f"mliap unified {source} {int(ghostneigh)}"
    pair_setup = [f"pair_style {mliap}", "pair_coeff * * O H"]
    if other_atom:
        pair_setup = ["create_atoms 3 single 0 0 0", "mass 3 1.0", f"pair_style hybrid zero {HARD_CUTOFF} {mliap}",
                      "pair_coeff * * mliap O H NULL", "pair_coeff * 3 zero"]
    lammps.lmp.commands_list(
        [
            "clear",
            *lammps.setup,
            "units metal",
            "atom_style charge",
            "atom_modify map array",
            f"boundary {'p p p' if periodic else 'm m m'}",
            f"region box block 0 {side} 0 {side} 0 {side}",
            f"create_box {3 if other_atom else 2} box",
            *(f"create_atoms {1 if z == 8 else 2} single {x} {y} {w}"
              for z, (x, y, w) in zip(WATER_Z, (WATER_R + 1.0) * scale, strict=True)),
            "mass 1 15.999",
            "mass 2 1.008",
            *pair_setup,
            *ghost_setup,
            "compute atom_pe all pe/atom",
            "compute summed_atom_pe all reduce sum c_atom_pe",
            "variable summed_atom_pe equal c_summed_atom_pe",
            "thermo_style custom step pe c_summed_atom_pe",  # So the computes are current after the run.
            "run 0",
        ]
    )
    return lammps_results(lammps.lmp)


def check_results(results, expected_energy, expected_forces):
    energy, summed_atom_energy, forces = results
    assert energy == pytest.approx(expected_energy, abs=1e-4)
    assert summed_atom_energy == pytest.approx(expected_energy, abs=1e-4)
    np.testing.assert_allclose(forces, expected_forces, atol=1e-4)


@ignore_sensitivity_warning
@WITH_EACH_LAMMPS
@pytest.mark.parametrize("model_device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
@pytest.mark.parametrize("distance_unit, energy_unit", [(None, None), (10.0, 27.2)], ids=["model_units", "converted"])
def test_mliap_basic(lammps, interface_class, energy_node, tmp_path, distance_unit, energy_unit, model_device):
    # The units are the model's units in LAMMPS units, e.g. 10 for a model in nm and LAMMPS in angstroms.
    scale = distance_unit or 1.0
    expected_energy, expected_forces = predict(energy_node)
    expected_energy *= energy_unit or 1.0
    expected_forces *= (energy_unit or 1.0) / scale
    unified = interface_class(energy_node, ELEMENTS, energy_unit=energy_unit, distance_unit=distance_unit,
                              model_device=torch.device(model_device))

    lammps.load(unified)
    check_results(run_water(lammps, "EXISTS", ISOLATED_BOX, scale), expected_energy, expected_forces)
    saved = tmp_path / "model.pt"
    torch.save(unified, saved)
    lammps.lmp.command("run 0")  # LAMMPS still holds this interface: saving it must not detach LAMMPS from it.
    check_results(lammps_results(lammps.lmp), expected_energy, expected_forces)
    # As an input script loads it.
    check_results(run_water(lammps, saved, ISOLATED_BOX, scale), expected_energy, expected_forces)


@ignore_sensitivity_warning
@WITH_EACH_LAMMPS
@pytest.mark.parametrize("other_atom", [False, True], ids=["water", "other_atom"])
@pytest.mark.parametrize("exchange", [True, False], ids=["exchange", "no_exchange"])
def test_mliap_with_periodic(
    lammps, request, monkeypatch, interface_class, energy_node, tmp_path, exchange, other_atom
):
    # Either the interface exchanges the features of ghost atoms, or LAMMPS gives ghost atoms their own neighbors.
    monkeypatch.setattr(hippynn.settings, "COMM_FEATURES_LAMMPS", exchange)
    if exchange and not lammps.kokkos:
        request.applymarker(pytest.mark.xfail(
            strict=True, reason="The feature exchange needs KOKKOS. Without it, and without ghostneigh, "
                                "the forces of multilayer models are wrong with ghost atoms in range."))
    # The box is smaller than the cutoff, so the second interaction layer needs the features of ghost atoms.
    box = 3.3
    expected_energy, expected_forces = predict(energy_node, WATER_R + 1.0, box)
    unified = interface_class(energy_node, ELEMENTS)

    lammps.load(unified)
    run = dict(box=box, periodic=True, ghostneigh=not exchange, other_atom=other_atom)
    check_results(run_water(lammps, "EXISTS", **run), expected_energy, expected_forces)
    saved = tmp_path / "model.pt"
    torch.save(unified, saved)
    # Loading must not add a second set of communication hooks, which would count ghost gradients twice.
    check_results(run_water(lammps, saved, **run), expected_energy, expected_forces)
    # The interface works on a copy, so the original model still works outside LAMMPS.
    np.testing.assert_allclose(predict(energy_node, WATER_R + 1.0, box)[1], expected_forces, atol=1e-5)


@ignore_sensitivity_warning
@WITH_EACH_LAMMPS
def test_mliap_atom_properties(lammps, interface_class, neural_network_node, energy_node, tmp_path):
    # The model also computes charges for the ghost atoms, which the callback shouldn't get.
    box = 3.3
    charges = hippynn.targets.HChargeNode("Charges", neural_network_node).atom_charges
    expected_energy, expected_forces, expected_charges = predict(energy_node, WATER_R + 1.0, box, charges)
    unified = interface_class(energy_node, ELEMENTS, atom_properties={"charges": charges})

    def write_charges(values, data):
        q = lammps.lmp.numpy.extract_atom("q")
        q[:data.nlistatoms] = values["charges"].squeeze(1).cpu()

    unified.atom_property_callback = write_charges
    lammps.load(unified)
    check_results(run_water(lammps, "EXISTS", box, periodic=True, ghostneigh=True), expected_energy, expected_forces)
    np.testing.assert_allclose(lammps.lmp.gather_atoms("q", 1, 1), expected_charges[:, 0], atol=1e-5)
    torch.save(unified, tmp_path / "model.pt")  # Without the callback, which can't be pickled.
