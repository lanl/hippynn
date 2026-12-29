"""
Save small models with older versions of hippynn, to test that they can still be loaded.

Usage, inside of the git repository::

    python tests/slop/make_saved_models.py <commit> [<commit> ...]

Models are saved in ``saved_models`` next to the repository, with a directory for each commit.
They are used by ``test_saved_models.py``.
"""

import io
import os
import subprocess
import sys
import tarfile
import tempfile
import traceback
import warnings
from pathlib import Path

NETWORK_PARAMETERS = {
    "possible_species": [0, 1, 6, 8],
    "n_features": 5,
    "n_sensitivities": 6,
    "dist_soft_min": 0.8,
    "dist_soft_max": 3.0,
    "dist_hard_max": 3.5,
    "n_interaction_layers": 2,
    "n_atom_layers": 1,
    "sensitivity_type": "inverse",
    "resnet": True,
}
BOND_PARAMETERS = {"dist_soft_min": 0.8, "dist_soft_max": 3.0, "dist_hard_max": 3.5, "n_dist": 6}


def make_arrays():
    """
    :return: positions of 8 systems with up to 6 atoms, which are padded with zeros, and the other database arrays
    """
    import torch

    generator = torch.Generator().manual_seed(0)
    grid = 1.2 * torch.cartesian_prod(*[torch.arange(2.0)] * 3)[:6]
    species = torch.tensor([[8, 6, 6, 1, 1, 1], [8, 6, 1, 1, 0, 0]] * 4)
    positions = grid + 0.2 * torch.rand((8, 6, 3), generator=generator)
    positions[species == 0] = 0
    return {
        "Z": species,
        "R": positions,
        "C": (9.0 + torch.rand((8, 1, 1), generator=generator)) * torch.eye(3),
        "E": torch.rand((8, 1), generator=generator),
        "F": torch.rand((8, 6, 3), generator=generator),
    }


def open_inputs():
    from hippynn.graphs import inputs

    return inputs.SpeciesNode(db_name="Z"), inputs.PositionsNode(db_name="R")


def periodic_inputs():
    from hippynn.graphs import inputs

    return *open_inputs(), inputs.CellNode(db_name="C")


def hipnn():
    from hippynn.graphs import networks, physics, targets

    species, positions = open_inputs()
    network = networks.Hipnn("network", (species, positions), module_kwargs=NETWORK_PARAMETERS)
    energy = targets.HEnergyNode("energy", network)
    force = physics.GradientNode("force", (energy, positions), sign=-1)
    bond_parameters = BOND_PARAMETERS | {"feature_sizes": network.torch_module.feature_sizes}
    bonds = targets.HBondNode("bonds", network, module_kwargs=bond_parameters)
    return *energy.children, force, *bonds.children, physics.PerAtom("per_atom", energy)


def higher_order(network_name, **module_kwargs):
    from hippynn.graphs import networks, physics, targets

    species, positions = open_inputs()
    network_class = getattr(networks, network_name)
    network = network_class("network", (species, positions), module_kwargs=NETWORK_PARAMETERS | module_kwargs)
    energy = targets.HEnergyNode("energy", network)
    return energy.mol_energy, physics.GradientNode("force", (energy, positions), sign=-1)


def hipnn_vec():
    return higher_order("HipnnVec")


def hipnn_quad():
    return higher_order("HipnnQuad")


def hiphop():
    return higher_order("HipHopnn", n_max=3, l_max=2)


def stress():
    from hippynn.graphs import networks, physics, targets
    from hippynn.graphs.gops import replace_node
    from hippynn.graphs.nodes import misc

    species, positions, cell = periodic_inputs()
    network = networks.Hipnn("network", (species, positions, cell), module_kwargs=NETWORK_PARAMETERS, periodic=True)
    energy = targets.HEnergyNode("energy", network)
    strain_class = physics.StrainInducer if hasattr(physics, "StrainInducer") else misc.StrainInducer
    strain = strain_class("strain", (positions, cell))
    replace_node(positions, strain.strained_coordinates)
    replace_node(cell, strain.strained_cell)
    derivatives = physics.StressForceNode("stress", (energy, strain.strain, positions, cell))
    return energy.mol_energy, *derivatives.children


def pair_finder(name, **module_kwargs):
    import torch
    from hippynn.graphs import find_unique_relative, networks, targets
    from hippynn.graphs.nodes import indexers, pairs
    from hippynn.graphs.nodes.tags import AtomIndexer

    species, positions, cell = periodic_inputs()
    # The pair finders look for an encoder in the graph.
    indexers.OneHotEncoder("encoder", (species,), species_set=torch.tensor(NETWORK_PARAMETERS["possible_species"]))
    pair_finder = getattr(pairs, name)("pairs", (positions, species, cell), dist_hard_max=3.5, **module_kwargs)
    atoms = find_unique_relative(pair_finder, AtomIndexer)
    network = networks.Hipnn("network", (atoms, pair_finder), module_kwargs=NETWORK_PARAMETERS)
    return (targets.HEnergyNode("energy", network).mol_energy,)


def numpy_pairs():
    return pair_finder("NumpyDynamicPairs")


def dynamic_pairs():
    return pair_finder("DynamicPeriodicPairs")


def kd_tree_pairs():
    return pair_finder("KDTreePairs")


def kd_tree_memory_pairs():
    return pair_finder("KDTreePairsMemory", skin=0.5)


def charges():
    from hippynn.graphs import networks, physics, targets
    from hippynn.layers.physics import WolfScreening

    import torch

    species, positions = open_inputs()
    network = networks.Hipnn("network", (species, positions), module_kwargs=NETWORK_PARAMETERS)
    charge = targets.HChargeNode("charge", network)
    # Some versions do not export all the screening functions.
    screenings = sys.modules[WolfScreening.__module__]
    damping = screenings.LocalDampingCosine(alpha=torch.tensor(1.5))
    screening = screenings.CombineScreenings([damping, WolfScreening(torch.tensor(0.1))])
    # The name of the third argument, which converts the units, is different in some versions.
    coulomb = physics.ScreenedCoulombEnergyNode("coulomb", charge, 14.4, cutoff_distance=3.5, screening=screening)
    energy = physics.CombineEnergyNode("energy", (targets.HEnergyNode("local", network), coulomb))
    force = physics.GradientNode("force", (energy, positions), sign=-1)
    dipole = physics.DipoleNode("dipole", charge)
    outputs = energy.mol_energy, force, dipole, physics.QuadrupoleNode("quadrupole", charge), charge.atom_charges
    return *outputs, physics.VecMag("magnitude", dipole)


def atomization():
    from hippynn.graphs import networks, targets

    network = networks.Hipnn("network", open_inputs(), module_kwargs=NETWORK_PARAMETERS)
    return targets.AtomizationEnergyNode("energy", network).children


def charge_equilibration():
    from hippynn.graphs import networks, physics

    network = networks.Hipnn("network", open_inputs(), module_kwargs=NETWORK_PARAMETERS)
    units = {"energy": "eV", "length": "Angstrom"}
    return physics.ChEQNode("equilibration", (network,), units=units, lower_bound=0.01).children


def excited_states():
    from hippynn.graphs import excited, networks, physics, targets

    species, positions = open_inputs()
    network = networks.Hipnn("network", (species, positions), module_kwargs=NETWORK_PARAMETERS)
    energy = targets.HEnergyNode("energy", network, module_kwargs={"n_target": 3})
    charge = targets.HChargeNode("charge", network, module_kwargs={"n_target": 3})
    force = physics.MultiGradientNode("force", energy.main_output, (positions,), signs=(-1,))
    coupling = excited.NACRMultiStateNode("coupling", (charge, positions, energy), module_kwargs={"n_target": 3})
    local = excited.LocalEnergyNode("local", network)
    return energy.mol_energy, force, physics.DipoleNode("dipole", charge), coupling, *local.children


def distances():
    import torch
    from hippynn.graphs.nodes import indexers, pairs

    species, positions, cell = periodic_inputs()
    indexers.OneHotEncoder("encoder", (species,), species_set=torch.tensor(NETWORK_PARAMETERS["possible_species"]))
    pair_finder = pairs.KDTreePairs("pairs", (positions, species, cell), dist_hard_max=3.5)
    neighbors = pairs.PaddedNeighborNode("neighbors", pair_finder)
    return *neighbors.children, *pairs.MinDistNode("distances", neighbors).children


def algebra():
    from hippynn.graphs import networks, targets

    network = networks.Hipnn("network", open_inputs(), module_kwargs=NETWORK_PARAMETERS)
    energy = targets.HEnergyNode("energy", network).mol_energy
    return -energy * 2 + 1, (energy - 3) / energy, energy**2


MODELS = (
    hipnn,
    hipnn_vec,
    hipnn_quad,
    hiphop,
    stress,
    numpy_pairs,
    dynamic_pairs,
    kd_tree_pairs,
    kd_tree_memory_pairs,
    charges,
    atomization,
    charge_equilibration,
    excited_states,
    distances,
    algebra,
)


def save_graph(directory, make_nodes):
    """
    Save a graph with its inputs and outputs.
    """
    import torch
    from hippynn.graphs import GraphModule, find_relatives, inputs

    torch.manual_seed(0)
    nodes = make_nodes()
    input_nodes = [n for n in find_relatives(nodes, inputs.InputNode)]
    model = GraphModule(input_nodes, nodes).double()
    arrays = make_arrays()
    values = [arrays[node.db_name] for node in input_nodes]
    values = [x.double() if x.is_floating_point() else x for x in values]
    outputs = model(*values)

    directory.mkdir(parents=True)
    torch.save(model, directory / "model.pt")
    torch.save({"inputs": values, "outputs": outputs}, directory / "values.pt")


def save_training(directory):
    """
    Train a model for two epochs, and save the outputs of the best model.
    """
    import torch
    import hippynn
    from hippynn.graphs import loss, networks, physics, targets
    from hippynn.experiment.controllers import PatienceController, RaiseBatchSizeOnPlateau

    torch.manual_seed(0)
    species, positions = open_inputs()
    network = networks.Hipnn("network", (species, positions), module_kwargs=NETWORK_PARAMETERS)
    energy = targets.HEnergyNode("energy", network, db_name="E")
    force = physics.GradientNode("force", (energy, positions), sign=-1, db_name="F")
    error = loss.MSELoss.of_node(energy) ** 0.5 + loss.MAELoss.of_node(force)
    train_loss = error + 1e-6 * loss.l2reg(network) + loss.Mean.of_node(energy.hierarchicality)
    losses = {"Error": error, "Rsq": loss.Rsq.of_node(energy), "Loss": train_loss}
    training_modules, db_info = hippynn.experiment.assemble_for_training(train_loss, losses)

    arrays = {k: v.numpy() for k, v in make_arrays().items() if k != "C"}
    database = hippynn.databases.Database(arrays, seed=0, test_size=2, valid_size=2, **db_info)
    optimizer = torch.optim.Adam(training_modules.model.parameters(), lr=1e-3)
    scheduler = RaiseBatchSizeOnPlateau(optimizer=optimizer, max_batch_size=4, patience=5)
    controller = PatienceController(
        optimizer=optimizer,
        scheduler=scheduler,
        batch_size=2,
        eval_batch_size=2,
        fraction_train_eval=1.0,
        max_epochs=2,
        stopping_key="Loss",
        termination_patience=5,
    )
    setup_params = hippynn.experiment.SetupParams(controller=controller, stopping_key="Loss")

    directory.mkdir(parents=True)
    previous = os.getcwd()
    os.chdir(directory)
    try:
        hippynn.experiment.setup_and_train(training_modules, database=database, setup_params=setup_params)
        model = training_modules.model.double()
        model.load_state_dict(torch.load("best_model.pt"))
        values = [make_arrays()[node.db_name] for node in model.input_nodes]
        values = [x.double() if x.is_floating_point() else x for x in values]
        torch.save({"inputs": values, "outputs": model(*values)}, "values.pt")
    finally:
        os.chdir(previous)


def save_models(directory):
    """
    Save the models which the imported version of hippynn can make.
    """
    names = [make_nodes.__name__ for make_nodes in MODELS] + ["training"]
    for name in names:
        try:
            if name == "training":
                save_training(directory / name)
            else:
                save_graph(directory / name, globals()[name])
        except Exception:
            print(f"{directory.name}: {name} could not be made. {traceback.format_exc(limit=-1).splitlines()[-1]}")


def save_models_from_commit(commit, directory):
    """
    Run this script with the version of hippynn from a commit.
    """
    git = lambda *args: subprocess.run(["git", *args], check=True, capture_output=True, cwd=Path(__file__).parent).stdout
    name = git("log", "-1", "--format=%cs-%h", commit).decode().strip()
    source = git("-C", git("rev-parse", "--show-toplevel").decode().strip(), "archive", commit, "hippynn")
    with tempfile.TemporaryDirectory() as temporary:
        tarfile.open(fileobj=io.BytesIO(source)).extractall(temporary, filter="data")
        path = os.pathsep.join([temporary, os.environ.get("PYTHONPATH", "")])
        subprocess.run(
            [sys.executable, "-W", "ignore", __file__, "--into", str(directory / name)],
            check=True,
            env=os.environ | {"PYTHONPATH": path, "HIPPYNN_PROGRESS": "none"},
        )


if __name__ == "__main__":
    if sys.argv[1] == "--into":
        save_models(Path(sys.argv[2]))
    else:
        for commit in sys.argv[1:]:
            save_models_from_commit(commit, Path(__file__).resolve().parents[3] / "saved_models")
