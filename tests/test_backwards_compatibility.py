"""
Test that models saved with older versions of hippynn still load, and give the same outputs.

These tests don't run by default. To run them, use one of::

    pytest tests/test_backwards_compatibility.py
    pytest --backwards-compatibility
"""

# How this works
# ==============
#
# The models aren't stored in the repository. The tests make them each time, with the older version of the code.
#
# For each commit in COMMITS, the `saved_models` fixture does the following, once for all tests:
#
#   1. It gets the source code of hippynn at that commit from git, and unpacks it in a temporary folder.
#      Your working tree and your installed hippynn don't change.
#   2. It runs this same file as a script, in a new process which imports the older version.
#      The script starts at the bottom of the file, and calls `save_all`.
#   3. `save_all` builds each model in MODELS, and saves it with some inputs and the outputs it has for them.
#      It also trains a model for two epochs, to get the files that a training leaves behind.
#
# Then the tests load the models with the present version, evaluate them for the same inputs, and compare the outputs.
#
# This takes about 10 seconds for each commit. If git doesn't have a commit, as in a shallow clone, its tests skip.
# If an older version can't make one of the models, the test of that model fails, since its files are missing.
# The error from the script is in the output of pytest, under "Captured stderr setup" of the first test for that commit.
#
#
# Where the models are saved
# ==========================
#
# They are in the temporary folder of pytest, which is `pytest-of-<user>/pytest-<run>` in the temporary folder of your system.
# To choose another place, use `--basetemp=<folder>`. Pytest empties that folder first, so give it one that you don't need.
#
#   older_version0/hippynn/       source code of the first commit
#   saved_models0/                models from the first commit
#       hipnn/model.pt            the model, saved with torch.save
#       hipnn/values.pt           its inputs and outputs
#       ...                       and so on, with a folder for each name in MODELS
#       training/                 checkpoints and other files from the training, and a values.pt
#   older_version1/, saved_models1/, ...     the same for the next commits
#
# Pytest deletes these by itself, and keeps those of the last three runs.
#
#
# How to change it
# ================
#
# To test another version, add its commit to COMMITS. Use commits from the development branch, since those of other
# branches can disappear.
#
# To test another model, write a function that takes the three input nodes and returns the output nodes, and add it to MODELS.
#
# To accept a failure, add the test to KNOWN_FAILURES. It still runs, but pytest reports it as "xfailed", and not as failed.
# If it passes after all, pytest reports it as "xpassed", and you can remove it from the table.
#
# The older versions run this file too. So the imports at the top, the models, and the functions that save them can only
# use what exists in all versions in COMMITS. The fixture and the tests can use anything from the present version, but
# import new things inside of the test.

import os
import shutil
import subprocess
import sys
import traceback
from functools import partial
from pathlib import Path

import pytest
import torch

import hippynn
from hippynn.experiment.controllers import PatienceController, RaiseBatchSizeOnPlateau
from hippynn.graphs import GraphModule, excited, find_relatives, find_unique_relative, inputs, loss, networks, physics, targets
from hippynn.graphs.gops import replace_node
from hippynn.graphs.nodes import indexers, pairs
from hippynn.graphs.nodes.tags import AtomIndexer
from hippynn.layers.physics.coulomb import CombineScreenings, LocalDampingCosine, WolfScreening
from hippynn.tools import active_directory

COMMITS = [
    "7166f91",  # March 2026, first version with SparsePairIndexer
    "8edb99a",  # December 2026
]

# Failures that we accept, with the reason. The keys are the names of the tests, as pytest prints them. For example:
#   "test_older_model_gives_same_outputs[7166f91-charges]": "The screening was wrong in this version.",
#   "test_older_training_loads[7166f91]": "The controller had other settings.",
KNOWN_FAILURES = {}

SPECIES = [0, 1, 6, 8]
CUTOFFS = {"dist_soft_min": 0.8, "dist_soft_max": 3.0, "dist_hard_max": 3.5}
NETWORK_PARAMETERS = CUTOFFS | {
    "possible_species": SPECIES,
    "n_features": 5,
    "n_sensitivities": 6,
    "n_interaction_layers": 2,
    "n_atom_layers": 1,
    "sensitivity_type": "inverse",
    "resnet": True,
}


# ---- The models. Each function takes the input nodes, and returns the output nodes. ----


def hipnn(species, positions, cell):
    network = networks.Hipnn("network", (species, positions), module_kwargs=NETWORK_PARAMETERS)
    energy = targets.HEnergyNode("energy", network)
    force = physics.GradientNode("force", (energy, positions), sign=-1)

    bond_parameters = CUTOFFS | {"n_dist": 6, "feature_sizes": network.torch_module.feature_sizes}
    bonds = targets.HBondNode("bonds", network, module_kwargs=bond_parameters)

    return *energy.children, force, *bonds.children, physics.PerAtom("per_atom", energy)


def higher_order(species, positions, cell, network_class, **parameters):
    network = network_class("network", (species, positions), module_kwargs=NETWORK_PARAMETERS | parameters)
    energy = targets.HEnergyNode("energy", network)
    force = physics.GradientNode("force", (energy, positions), sign=-1)
    return energy.mol_energy, force


def stress(species, positions, cell):
    network = networks.Hipnn("network", (species, positions, cell), module_kwargs=NETWORK_PARAMETERS, periodic=True)
    energy = targets.HEnergyNode("energy", network)

    # The stress is a derivative with respect to a strain of the positions and the cell.
    strain = physics.StrainInducer("strain", (positions, cell))
    replace_node(positions, strain.strained_coordinates)
    replace_node(cell, strain.strained_cell)
    derivatives = physics.StressForceNode("stress", (energy, strain.strain, positions, cell))

    return energy.mol_energy, *derivatives.children


def pair_finder(species, positions, cell, pair_finder_class, **parameters):
    # The pair finders look for an encoder in the graph.
    indexers.OneHotEncoder("encoder", (species,), species_set=torch.tensor(SPECIES))
    finder = pair_finder_class("pairs", (positions, species, cell), dist_hard_max=3.5, **parameters)

    atoms = find_unique_relative(finder, AtomIndexer)
    network = networks.Hipnn("network", (atoms, finder), module_kwargs=NETWORK_PARAMETERS)
    energy = targets.HEnergyNode("energy", network)
    return (energy.mol_energy,)


def neighbor_distances(species, positions, cell):
    indexers.OneHotEncoder("encoder", (species,), species_set=torch.tensor(SPECIES))
    finder = pairs.KDTreePairs("pairs", (positions, species, cell), dist_hard_max=3.5)
    neighbors = pairs.PaddedNeighborNode("neighbors", finder)
    distances = pairs.MinDistNode("distances", neighbors)
    return *neighbors.children, *distances.children


def charges(species, positions, cell):
    network = networks.Hipnn("network", (species, positions), module_kwargs=NETWORK_PARAMETERS)
    charge = targets.HChargeNode("charge", network)

    # These are in double precision, because older versions calculated a part of the Wolf screening in the precision of alpha.
    damping_distance = torch.tensor(1.5, dtype=torch.float64)
    wolf_alpha = torch.tensor(0.1, dtype=torch.float64)
    screening = CombineScreenings([LocalDampingCosine(damping_distance), WolfScreening(wolf_alpha)])

    # The third argument converts the units. It is given by position, because its name depends on the version.
    coulomb = physics.ScreenedCoulombEnergyNode("coulomb", charge, 14.4, cutoff_distance=3.5, screening=screening)
    local_energy = targets.HEnergyNode("local_energy", network)
    energy = physics.CombineEnergyNode("energy", (local_energy, coulomb))
    force = physics.GradientNode("force", (energy, positions), sign=-1)

    dipole = physics.DipoleNode("dipole", charge)
    quadrupole = physics.QuadrupoleNode("quadrupole", charge)
    dipole_size = physics.VecMag("dipole_size", dipole)

    return energy.mol_energy, force, charge.atom_charges, dipole, quadrupole, dipole_size


def charge_equilibration(species, positions, cell):
    network = networks.Hipnn("network", (species, positions), module_kwargs=NETWORK_PARAMETERS)
    units = {"energy": "eV", "length": "Angstrom"}
    return physics.ChEQNode("equilibration", (network,), units=units, lower_bound=0.01).children


def atomization_energy(species, positions, cell):
    network = networks.Hipnn("network", (species, positions), module_kwargs=NETWORK_PARAMETERS)
    return targets.AtomizationEnergyNode("energy", network).children


def excited_states(species, positions, cell):
    # LocalEnergyNode is left out, because it could not be built in older versions.
    network = networks.Hipnn("network", (species, positions), module_kwargs=NETWORK_PARAMETERS)
    energy = targets.HEnergyNode("energy", network, module_kwargs={"n_target": 3})
    charge = targets.HChargeNode("charge", network, module_kwargs={"n_target": 3})

    force = physics.MultiGradientNode("force", energy.main_output, (positions,), signs=(-1,))
    dipole = physics.DipoleNode("dipole", charge)
    coupling = excited.NACRMultiStateNode("coupling", (charge, positions, energy), module_kwargs={"n_target": 3})

    return energy.mol_energy, force, dipole, coupling


def algebra(species, positions, cell):
    network = networks.Hipnn("network", (species, positions), module_kwargs=NETWORK_PARAMETERS)
    energy = targets.HEnergyNode("energy", network).mol_energy
    return -energy * 2 + 1, (energy - 3) / energy, energy**2


MODELS = {
    "hipnn": hipnn,
    "hipnn_vec": partial(higher_order, network_class=networks.HipnnVec),
    "hipnn_quad": partial(higher_order, network_class=networks.HipnnQuad),
    "hiphop": partial(higher_order, network_class=networks.HipHopnn, n_max=3, l_max=2),
    "stress": stress,
    "numpy_pairs": partial(pair_finder, pair_finder_class=pairs.NumpyDynamicPairs),
    "dynamic_pairs": partial(pair_finder, pair_finder_class=pairs.DynamicPeriodicPairs),
    "kd_tree_pairs": partial(pair_finder, pair_finder_class=pairs.KDTreePairs),
    "kd_tree_memory_pairs": partial(pair_finder, pair_finder_class=pairs.KDTreePairsMemory, skin=0.5),
    "neighbor_distances": neighbor_distances,
    "charges": charges,
    "charge_equilibration": charge_equilibration,
    "atomization_energy": atomization_energy,
    "excited_states": excited_states,
    "algebra": algebra,
}


# ---- Saving the models. This runs with the older version. ----


def make_arrays():
    """
    :return: database arrays for 8 systems with 6 or 4 atoms. Systems with 4 atoms are padded with zeros.
        All models and arrays are in double precision, so that the outputs can be compared with a tight tolerance.
    """
    species = torch.tensor([[8, 6, 6, 1, 1, 1], [8, 6, 1, 1, 0, 0]] * 4)

    # Put the atoms near the corners of a cube, so that none are too close to each other.
    corners = 1.2 * torch.cartesian_prod(*[torch.arange(2.0)] * 3)[:6]
    positions = corners + 0.2 * torch.rand(8, 6, 3)
    positions[species == 0] = 0

    return {
        "species": species,
        "positions": positions.double(),
        "cell": (9 + torch.rand(8, 1, 1).double()) * torch.eye(3),
        "energy": torch.rand(8, 1).double(),
        "force": torch.rand(8, 6, 3).double(),
    }


def make_input_nodes():
    return inputs.SpeciesNode(db_name="species"), inputs.PositionsNode(db_name="positions"), inputs.CellNode(db_name="cell")


def save_values(model, directory):
    """
    Save inputs for a model, and the outputs that it has for them.
    """
    # Make new arrays for each model, because calculating a force changes the positions to require gradients.
    arrays = make_arrays()
    input_values = [arrays[node.db_name] for node in model.input_nodes]
    torch.save({"inputs": input_values, "outputs": model(*input_values)}, directory / "values.pt")


def save_model(make_output_nodes, directory):
    output_nodes = make_output_nodes(*make_input_nodes())
    input_nodes = list(find_relatives(output_nodes, inputs.InputNode))
    model = GraphModule(input_nodes, output_nodes).double()

    directory.mkdir()
    torch.save(model, directory / "model.pt")
    save_values(model, directory)


def save_training(directory):
    """
    Train a model for two epochs, which saves its checkpoints, and save the outputs of the best model.
    """
    species, positions, _ = make_input_nodes()
    network = networks.Hipnn("network", (species, positions), module_kwargs=NETWORK_PARAMETERS)
    energy = targets.HEnergyNode("energy", network, db_name="energy")
    force = physics.GradientNode("force", (energy, positions), sign=-1, db_name="force")

    # Use many kinds of loss nodes, since the checkpoint has them too.
    error = loss.MSELoss.of_node(energy) ** 0.5 + loss.MAELoss.of_node(force)
    train_loss = error + 1e-6 * loss.l2reg(network) + loss.Mean.of_node(energy.hierarchicality)
    validation_losses = {"Error": error, "Rsq": loss.Rsq.of_node(energy), "Loss": train_loss}
    training_modules, db_info = hippynn.experiment.assemble_for_training(train_loss, validation_losses)
    training_modules.model.double()

    arrays = make_arrays()
    numpy_arrays = {name: arrays[name].numpy() for name in ("species", "positions", "energy", "force")}
    database = hippynn.databases.Database(numpy_arrays, seed=0, test_size=2, valid_size=2, **db_info)

    optimizer = torch.optim.Adam(training_modules.model.parameters(), lr=1e-3)
    scheduler = RaiseBatchSizeOnPlateau(optimizer=optimizer, max_batch_size=4, patience=5)
    controller = PatienceController(
        optimizer=optimizer,
        scheduler=scheduler,
        batch_size=2,
        eval_batch_size=2,
        fraction_train_eval=1.0,  # The default is a tenth, which is less than one system here.
        max_epochs=2,
        stopping_key="Loss",
        termination_patience=5,
    )
    setup_params = hippynn.experiment.SetupParams(controller=controller, stopping_key="Loss")

    with active_directory(directory):
        hippynn.experiment.setup_and_train(training_modules, database=database, setup_params=setup_params)

    training_modules.model.load_state_dict(torch.load(directory / "best_model.pt"))
    save_values(training_modules.model, directory)


def save_all(directory):
    torch.manual_seed(0)

    for name, make_output_nodes in MODELS.items():
        try:
            save_model(make_output_nodes, directory / name)
        except Exception:
            # Go on with the other models. The test of this one fails, because its files are missing.
            print(f"Could not make the model {name}:", file=sys.stderr)
            traceback.print_exc()

    save_training(directory / "training")


# ---- The tests. These run with the present version. ----

pytestmark = [pytest.mark.slow, pytest.mark.filterwarnings("ignore")]


@pytest.fixture(scope="module", params=COMMITS)
def saved_models(request, tmp_path_factory):
    """
    Directory with the models saved by an older version. They are made once for all tests.
    """
    commit = request.param
    repository = Path(__file__).parents[1]

    # A shallow clone doesn't have the older commits.
    find_commit = subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=repository)
    if find_commit.returncode != 0:
        pytest.skip(f"git does not have the commit {commit}")

    # Get the source code of the older version.
    older_version = tmp_path_factory.mktemp("older_version")
    archive = older_version / "hippynn.tar"
    subprocess.run(["git", "archive", f"--output={archive}", commit, "hippynn"], check=True, cwd=repository)
    shutil.unpack_archive(archive, older_version, filter="data")

    # Run this file with it. PYTHONPATH comes before the installed packages, so this imports the older version.
    directory = tmp_path_factory.mktemp("saved_models")
    environment = os.environ | {"PYTHONPATH": str(older_version)}
    subprocess.run([sys.executable, "-W", "ignore", __file__, str(directory)], check=True, env=environment)

    return directory


@pytest.fixture(autouse=True)
def accept_known_failures(request):
    if request.node.name in KNOWN_FAILURES:
        request.applymarker(pytest.mark.xfail(reason=KNOWN_FAILURES[request.node.name]))


def check_outputs(model, directory):
    """
    Compare the outputs of a loaded model with those from the older version.
    """
    values = torch.load(directory / "values.pt")
    outputs = model(*values["inputs"])
    torch.testing.assert_close(list(outputs), list(values["outputs"]), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("name", MODELS)
def test_older_model_gives_same_outputs(saved_models, name):
    directory = saved_models / name
    model = torch.load(directory / "model.pt", weights_only=False)
    check_outputs(model, directory)


def test_older_training_loads(saved_models):
    from hippynn.experiment import load_checkpoint, load_model_from_active_directory

    directory = saved_models / "training"

    with active_directory(directory, create=False):
        model = load_model_from_active_directory()
        check_outputs(model, directory)

        # The checkpoint also has the optimizer, the controller and the losses.
        load_checkpoint("experiment_structure.pt", "best_checkpoint.pt")


if __name__ == "__main__":
    save_all(Path(sys.argv[1]))
