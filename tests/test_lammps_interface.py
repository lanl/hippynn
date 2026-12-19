"""ML-IAP tests use stand-ins for LAMMPS. Only the integration test needs LAMMPS."""
import io
import os
import subprocess
import sys
import threading
from importlib import import_module
from types import ModuleType

import numpy as np
import pytest
import torch

import hippynn
from hippynn.graphs import GraphModule, inputs, networks, physics, targets

from conftest import ignore_sensitivity_warning, requires_cuda

# The stand-ins without exchange intentionally exercise the single-rank fallback.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Lammps feature communication was requested but not available:UserWarning"
)


def test_hippynn_imports_when_lammps_mliap_cannot_load(tmp_path):
    # A lammps package whose mliap fails the way LAMMPS's does when it can't find libpython.
    lammps = tmp_path / "lammps"
    (lammps / "mliap").mkdir(parents=True)
    (lammps / "__init__.py").write_text("")
    (lammps / "mliap" / "__init__.py").write_text('raise OSError("Unable to locate python shared library")')
    path = os.pathsep.join(filter(None, [str(tmp_path), os.environ.get("PYTHONPATH")]))
    # In a new process, because conftest.py has already imported hippynn here.
    result = subprocess.run([sys.executable, "-c", "import hippynn, lammps; print(lammps.__file__)"],
                            env={**os.environ, "PYTHONPATH": path}, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith(str(tmp_path))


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
WATER_ELEMS = [ELEMENTS.index("O"), ELEMENTS.index("H"), ELEMENTS.index("H")]


def energy_node(seed=0):
    torch.manual_seed(seed)
    species = inputs.SpeciesNode(db_name="Z")
    positions = inputs.PositionsNode(db_name="R")
    network = networks.Hipnn(
        "HIPNN",
        (species, positions),
        module_kwargs={
            "possible_species": SPECIES,
            "n_features": 8,
            "n_sensitivities": 8,
            "dist_soft_min": 0.5,
            "dist_soft_max": 2.5,
            "dist_hard_max": 3.0,
            "n_interaction_layers": 2,
            "n_atom_layers": 1,
            "sensitivity_type": "inverse",
            "resnet": True,
        },
    )
    return targets.HEnergyNode("E", network)


def predict(energy):
    """Energy and forces of the water molecule from the model itself."""
    species = energy.find_unique_relative(inputs.SpeciesNode)
    positions = energy.find_unique_relative(inputs.PositionsNode)
    forces = physics.GradientNode("F", (energy, positions), sign=-1)
    model = GraphModule([species, positions], [energy.system_energy, forces])
    coordinates = torch.tensor(WATER_R[None], dtype=torch.float32, requires_grad=True)
    total, force = model(torch.tensor([WATER_Z]), coordinates)
    return total.item(), force.detach().numpy()[0]


def water_pairs():
    """A full neighbor list of the isolated water molecule, with LAMMPS' displacement x[j] - x[i]."""
    pairs = [(i, j) for i in range(3) for j in range(3) if i != j]
    pair_i = np.array([i for i, _ in pairs], dtype=np.int32)
    pair_j = np.array([j for _, j in pairs], dtype=np.int32)
    return pair_i, pair_j, WATER_R[pair_j] - WATER_R[pair_i]


class StandInData:
    """What the CPU ``MLIAPData`` gives the interface for an isolated molecule: a full neighbor list, no ghosts."""

    def __init__(self):
        self.ntotal = self.nlistatoms = 3
        self.elems = np.asarray(WATER_ELEMS, dtype=np.int32)
        self.pair_i, self.pair_j, self.rij = water_pairs()
        self.npairs = len(self.pair_i)
        self.f = np.zeros((3, 3))
        self.energy = None
        self.eatoms = None
        self.not_picklable = lambda: None  # As LAMMPS' own data object isn't.

    def update_pair_forces(self, fij):
        # As LAMMPS' update_pair_forces does for local atoms.
        np.add.at(self.f, self.pair_i, fij)
        np.subtract.at(self.f, self.pair_j, fij)


class KokkosStandInData:
    """What the KOKKOS ``MLIAPData`` gives the interface, with LAMMPS' data on ``device``: the CPU for KOKKOS OpenMP."""

    def __init__(self, device="cpu"):
        pair_i, pair_j, rij = water_pairs()
        self.ntotal = self.nlistatoms = 3
        self.elems = torch.tensor(WATER_ELEMS, dtype=torch.int32, device=device)
        self.pair_i, self.pair_j = torch.tensor(pair_i, device=device), torch.tensor(pair_j, device=device)
        self.rij = torch.tensor(rij, device=device)
        self.npairs = len(pair_i)
        self.eatoms = torch.zeros(3, dtype=torch.float64, device=device)
        self.f = torch.zeros(3, 3, dtype=torch.float64, device=device)
        self.energy = None
        self.pair_forces = []

    def accumulate_forces(self, fij):
        self.f.index_add_(0, self.pair_i.long(), fij)
        self.f.index_add_(0, self.pair_j.long(), -fij)

    def update_pair_forces_cpu(self, fij):
        self.accumulate_forces(fij)
        self.pair_forces.append(("cpu", fij.device.type))

    def update_pair_forces_gpu(self, fij):
        self.accumulate_forces(fij)
        self.pair_forces.append(("gpu", fij.device.type))


KokkosStandInData.__module__ = "mliap_unified_couple_kokkos"


class ExchangingKokkosStandInData(KokkosStandInData):
    """KOKKOS data that offers LAMMPS' feature exchange, recording each exchange. One rank: nothing to exchange."""

    def __init__(self):
        super().__init__()
        self.exchanges = []

    def forward_exchange(self, local_features, ghost_features, n_features):
        self.exchanges.append("forward")

    def reverse_exchange(self, local_gradients, ghost_gradients, n_features):
        self.exchanges.append("reverse")


ExchangingKokkosStandInData.__module__ = "mliap_unified_couple_kokkos"


def keep_output(module, inputs, output):
    """A user's forward hook, which saving and loading must keep."""


def second_interaction_layer(unified):
    (network,) = [module for module in unified.graph.modules() if isinstance(module, hippynn.networks.hipnn.Hipnn)]
    return network.interaction_layers[1]


def unpickled(unified):
    """The interface as LAMMPS loads it, from a pickle."""
    buffer = io.BytesIO()
    torch.save(unified, buffer)
    buffer.seek(0)
    return torch.load(buffer, weights_only=False)


@ignore_sensitivity_warning
@pytest.mark.parametrize("data_class", [StandInData, KokkosStandInData])
def test_mliap_matches_the_model_with_species_in_model_order(interface_class, data_class):
    energy = energy_node()
    data = data_class()
    interface_class(energy, ELEMENTS).compute_forces(data)
    expected_energy, expected_forces = predict(energy)
    assert data.energy == pytest.approx(expected_energy, abs=1e-5)
    assert float(data.eatoms.sum()) == pytest.approx(expected_energy, abs=1e-5)
    np.testing.assert_allclose(data.f, expected_forces, atol=1e-5)


@ignore_sensitivity_warning
@pytest.mark.parametrize("distance_unit, energy_unit", [(None, None), (10.0, None), (None, 27.2), (10.0, 27.2)])
def test_mliap_forces_are_the_energy_gradient_in_lammps_units(interface_class, distance_unit, energy_unit):
    # distance_unit is the model's distance unit in LAMMPS units, e.g. 10 for a model in nm and LAMMPS in angstroms.
    energy = energy_node()
    model_energy, _ = predict(energy)  # Before the interface casts the shared model to float64.
    unified = interface_class(energy, ELEMENTS, compute_dtype=torch.float64,
                             energy_unit=energy_unit, distance_unit=distance_unit)
    scale = distance_unit or 1.0
    assert 2 * unified.rcutfac == pytest.approx(3.0 * scale)  # The model's dist_hard_max, in LAMMPS units.

    def evaluate(positions):
        data = StandInData()
        data.rij = positions[data.pair_j] - positions[data.pair_i]
        unified.compute_forces(data)
        return data

    positions = WATER_R * scale
    data = evaluate(positions)
    assert data.energy == pytest.approx((energy_unit or 1.0) * model_energy, rel=1e-5)
    step = 1e-5 * scale
    for atom, axis in [(0, 1), (2, 0)]:
        plus, minus = positions.copy(), positions.copy()
        plus[atom, axis] += step
        minus[atom, axis] -= step
        derivative = (evaluate(plus).energy - evaluate(minus).energy) / (2 * step)
        assert data.f[atom, axis] == pytest.approx(-derivative, rel=1e-6)


@ignore_sensitivity_warning
@pytest.mark.parametrize("distance_unit", [0.0, -10.0, float("nan"), float("inf"), float("-inf")])
def test_mliap_rejects_a_distance_unit_that_is_not_positive_and_finite(interface_class, distance_unit):
    with pytest.raises(ValueError, match="distance_unit must be a positive, finite number"):
        interface_class(energy_node(), ELEMENTS, distance_unit=distance_unit)
    # Earlier versions saved any value.
    saved = interface_class(energy_node(), ELEMENTS)
    saved.distance_unit = distance_unit
    del saved.rcutfac_in_lammps_units
    with pytest.raises(ValueError, match="distance_unit must be a positive, finite number"):
        unpickled(saved)


@ignore_sensitivity_warning
def test_mliap_converts_the_cutoff_of_an_interface_saved_in_model_units(interface_class):
    unified = interface_class(energy_node(), ELEMENTS, distance_unit=10.0)
    # As saved by earlier versions, which kept the cutoff in model units.
    unified.rcutfac /= 10.0
    del unified.rcutfac_in_lammps_units
    loaded = unpickled(unified)
    assert 2 * loaded.rcutfac == pytest.approx(30.0)
    assert 2 * unpickled(loaded).rcutfac == pytest.approx(30.0)


@ignore_sensitivity_warning
def test_mliap_saves_without_the_lammps_data_or_interface(interface_class):
    unified = interface_class(energy_node(), ELEMENTS)

    def broken_graph(*inputs):
        raise RuntimeError("the model failed")

    unified.graph = broken_graph
    with pytest.raises(RuntimeError, match="the model failed"):
        unified.compute_forces(StandInData())
    assert unified.mliap_data is None
    unified.graph = interface_class(energy_node(), ELEMENTS).graph
    # LAMMPS attaches an object that can't be pickled when it loads the interface.
    live_interface = unified.interface = threading.Lock()
    assert unpickled(unified).interface is None
    assert unified.interface is live_interface


@ignore_sensitivity_warning
def test_mliap_shared_model_exchanges_only_for_the_active_interface(interface_class):
    energy = energy_node()
    expected_energy, expected_forces = predict(energy)
    first = interface_class(energy, ELEMENTS)
    second = interface_class(energy, ELEMENTS)

    for interface in (first, second, first):
        data = ExchangingKokkosStandInData()
        interface.compute_forces(data)
        assert data.exchanges == ["forward", "reverse"]
        assert data.energy == pytest.approx(expected_energy, abs=1e-5)
        np.testing.assert_allclose(data.f, expected_forces, atol=1e-5)

    # The original model must still work outside LAMMPS.
    np.testing.assert_allclose(predict(energy)[1], expected_forces, atol=1e-5)


@ignore_sensitivity_warning
def test_mliap_failed_exchange_releases_shared_model(interface_class):
    def fail(*args):
        raise RuntimeError("exchange failed")

    energy = energy_node()
    first = interface_class(energy, ELEMENTS)
    data = ExchangingKokkosStandInData()
    data.forward_exchange = fail
    with pytest.raises(RuntimeError, match="exchange failed"):
        first.compute_forces(data)

    other = ExchangingKokkosStandInData()
    interface_class(energy, ELEMENTS).compute_forces(other)
    assert other.exchanges == ["forward", "reverse"]


@ignore_sensitivity_warning
def test_mliap_exchanges_features_once_per_layer_after_saving_and_loading(interface_class, monkeypatch):
    def exchanges(interface):
        data = ExchangingKokkosStandInData()
        interface.compute_forces(data)
        return sorted(data.exchanges)

    # Two interaction layers: the features entering the second one are exchanged, and their gradients.
    once = ["forward", "reverse"]
    unified = interface_class(energy_node(), ELEMENTS)
    layer = second_interaction_layer(unified)
    layer.register_forward_hook(keep_output)
    assert exchanges(unified) == once
    loaded = unpickled(unified)
    assert exchanges(unified) == once
    assert exchanges(loaded) == once
    assert exchanges(unpickled(loaded)) == once
    assert keep_output in second_interaction_layer(unpickled(loaded))._forward_hooks.values()

    # Earlier versions saved the model with the interface's comm hooks on it, as a step left them.
    buffer = io.BytesIO()
    with monkeypatch.context() as patch:
        patch.setattr(interface_class, "__getstate__", lambda self: self.__dict__.copy())
        unified.install_lammps_comm_hooks()
        torch.save(unified, buffer)
    unified.uninstall_hooks()
    buffer.seek(0)
    assert exchanges(torch.load(buffer, weights_only=False)) == once


@ignore_sensitivity_warning
@pytest.mark.parametrize(
    "data_class, expected_exchanges",
    [(StandInData, []), (ExchangingKokkosStandInData, ["forward", "reverse"])],
)
@pytest.mark.parametrize("ntotal", [0, 3])
def test_mliap_ranks_without_local_atoms_report_zero_energy_and_exchange_features(
    interface_class, data_class, expected_exchanges, ntotal
):
    unified = interface_class(energy_node(), ELEMENTS)
    data = data_class()
    data.nlistatoms = data.npairs = 0
    data.ntotal = ntotal
    data.energy = 1.0  # LAMMPS keeps the energy of the previous step.
    if ntotal == 0:
        del data.elems  # LAMMPS cannot expose the array on a rank with no atoms at all.
    unified.compute_forces(data)
    assert getattr(data, "exchanges", []) == expected_exchanges
    assert data.energy == 0
    if data_class is StandInData:
        assert data.eatoms is None
        assert not data.f.any()
    else:
        assert not data.pair_forces


@ignore_sensitivity_warning
def test_mliap_uses_and_casts_the_parameters_of_the_model_it_is_given(interface_class):
    energy = energy_node()
    model = GraphModule([energy.find_unique_relative(inputs.SpeciesNode),
                         energy.find_unique_relative(inputs.PositionsNode)], [energy])
    model_parameters = {id(p) for p in model.parameters()}
    unified = interface_class(energy, ELEMENTS, compute_dtype=torch.float64)
    parameters = list(unified.graph.parameters())
    assert {id(p) for p in parameters} == model_parameters
    assert {p.dtype for p in parameters if p.is_floating_point()} == {torch.float64}


@ignore_sensitivity_warning
@requires_cuda
@pytest.mark.parametrize("lammps_data", ["cpu", "kokkos-cpu", "kokkos-cuda"])
def test_mliap_runs_on_its_model_device_when_built_directly_and_after_saving(interface_class, lammps_data):
    energy = energy_node()
    expected_energy, expected_forces = predict(energy)
    unified = interface_class(energy, ELEMENTS, model_device=torch.device("cuda"))

    def check(interface):
        if lammps_data == "cpu":
            data = StandInData()
        else:
            data = KokkosStandInData(lammps_data.removeprefix("kokkos-"))
        interface.compute_forces(data)
        assert data.energy == pytest.approx(expected_energy, abs=1e-4)
        forces = data.f if lammps_data == "cpu" else data.f.cpu().numpy()
        np.testing.assert_allclose(forces, expected_forces, atol=1e-4)
        if lammps_data != "cpu":
            # Results stay on the device of the LAMMPS data.
            assert float(data.eatoms.sum()) == pytest.approx(expected_energy, abs=1e-4)
            expected_path = ("gpu", "cuda") if lammps_data == "kokkos-cuda" else ("cpu", "cpu")
            assert data.pair_forces == [expected_path]

    check(unified)
    loaded = unpickled(unified)
    assert {p.device.type for p in unified.graph.parameters()} == {"cuda"}  # Saving moved nothing.
    check(unified)
    check(loaded)


@ignore_sensitivity_warning
@pytest.mark.parametrize("distance_unit", [None, 10.0])
@pytest.mark.parametrize("from_file", [False, True], ids=["built", "file"])
def test_mliap_runs_in_lammps(tmp_path, distance_unit, from_file):
    try:
        from lammps import lammps as Lammps
        import_module("lammps.mliap.mliap_unified_abc")
    except (ImportError, OSError) as error:
        pytest.skip(f"LAMMPS ML-IAP unavailable: {error}")
    from hippynn.interfaces.lammps_interface import MLIAPInterface

    lmp = Lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    try:
        if not lmp.has_style("pair", "mliap"):
            pytest.skip("this LAMMPS library has no mliap pair style")
        from lammps import mliap

        energy = energy_node()
        mliap.activate_mliappy(lmp)
        unified = MLIAPInterface(energy, ELEMENTS, distance_unit=distance_unit)
        if from_file:  # As an input script loads it.
            source = tmp_path / "model.pt"
            torch.save(unified, source)
        else:
            mliap.load_unified(unified)
            source = "EXISTS"
        # distance_unit is the model's distance unit in LAMMPS units, so LAMMPS sees the molecule that much larger.
        scale = distance_unit or 1.0
        lmp.commands_list(
            [
                "units metal",
                "atom_style atomic",
                "atom_modify map array",
                "boundary m m m",
                f"region box block {-5 * scale} {5 * scale} {-5 * scale} {5 * scale} {-5 * scale} {5 * scale}",
                "create_box 2 box",
                *(f"create_atoms {1 if z == 8 else 2} single {x} {y} {w}"
                  for z, (x, y, w) in zip(WATER_Z, WATER_R * scale)),
                "mass 1 15.999",
                "mass 2 1.008",
                f"pair_style mliap unified {source} 0",
                "pair_coeff * * O H",
                "run 0",
            ]
        )
        expected_energy, expected_forces = predict(energy)
        assert lmp.get_thermo("pe") == pytest.approx(expected_energy, abs=1e-5)
        forces = np.array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3)
        np.testing.assert_allclose(forces, expected_forces / scale, atol=1e-5)
        if not from_file:  # LAMMPS holds this object: saving it must not detach LAMMPS from it.
            live_interface = unified.interface
            assert live_interface is not None
            loaded = unpickled(unified)
            assert loaded.interface is None
            assert unified.interface is live_interface
            lmp.command("run 0")
            assert lmp.get_thermo("pe") == pytest.approx(expected_energy, abs=1e-5)
    finally:
        lmp.close()
