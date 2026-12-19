"""
Example script for training HIP-NN directly from the ANI1x_datasets h5 file.

This script was designed for an external dataset available at
https://doi.org/10.6084/m9.figshare.c.4712477

For info on the dataset, see the following publication:
Smith, J.S., Zubatyuk, R., Nebgen, B. et al.
The ANI-1ccx and ANI-1x data sets, coupled-cluster and density functional
theory properties for molecules. Sci Data 7, 134 (2020).
https://doi.org/10.1038/s41597-020-0473-z

The script can also train on the ANI-2x h5 file (wB97X/6-31G*, grouped by number of atoms)
by passing `--dataset ani2x --anidata_location /path/to/ANI-2x-wB97X-631Gd.h5`.

"""

import argparse
import torch
import hippynn
import ase.units


def make_model(network_params, tensor_model, tensor_order, tensor_factors, atomization_consistent, species_key):
    """
    Build the model graph for energy and potentially force prediction.
    """
    from hippynn.graphs import inputs, networks, targets, physics

    if tensor_order == 0 or tensor_model == "NONE":
        net_class = networks.Hipnn
    else:
        if tensor_model == "TS":
            net_class = {
                1: networks.HipnnVec,
                2: networks.HipnnQuad,
            }[tensor_order]
        elif tensor_model == "HOP":
            net_class = networks.HipHopnn
            network_params["l_max"] = tensor_order
            network_params["n_max"] = tensor_factors

    species = inputs.SpeciesNode(db_name=species_key)
    positions = inputs.PositionsNode(db_name="coordinates")
    network = net_class("hipnn_model", (species, positions), module_kwargs=network_params)

    if not atomization_consistent:
        henergy = targets.HEnergyNode("HEnergy", network)
    else:
        henergy = targets.AtomizationEnergyNode("HEnergy", network)

    force = physics.GradientNode("forces", (henergy, positions), sign=-1)

    return network, henergy, force


def make_loss(network, henergy, force, force_training, l2_weight):
    """
    Build the loss graph for energy and force error.
    """
    from hippynn.graphs.nodes.loss import MSELoss, MAELoss, Rsq, Mean, l2reg

    losses = {
        "T-RMSE": MSELoss.of_node(henergy) ** (1 / 2),
        "T-MAE": MAELoss.of_node(henergy),
        "T-RSQ": Rsq.of_node(henergy),
        "T-Hier": Mean.of_node(henergy.hierarchicality),
        "L2Reg": l2reg(network),
    }

    force_losses = {
        "F-RMSE": MSELoss.of_node(force) ** (1 / 2),
        "F-MAE": MAELoss.of_node(force),
        "F-RSQ": Rsq.of_node(force),
    }

    losses["EnergyTotal"] = losses["T-RMSE"] + losses["T-MAE"]
    losses["LossTotal"] = losses["EnergyTotal"] + losses["T-Hier"] + l2_weight * losses["L2Reg"]
    if force_training:
        losses.update(force_losses)
        losses["ForceTotal"] = losses["F-RMSE"] + losses["F-MAE"]
        losses["LossTotal"] = losses["LossTotal"] + losses["ForceTotal"]

    return losses


# wb97x-6-31g*, G16. Doesn't need to be exact for most models, except atomization consistent.
# # # Old values with singlet/triplet multiplicity only
# # SELF_ENERGY_APPROX = {'C': -37.764142, 'H': -0.4993212, 'N': -54.4628753, 'O': -74.940046}
# Recalculated with appropriate vacuum multiplicity
# SELF_ENERGY_APPROX = {"C": -37.8338334397, "H": -0.499321232710, "N": -54.5732824628, "O": -75.0424519384}
# Computed by https://github.com/rcorrigan at wb97x/6-31g* theory
SELF_ENERGY_APPROX =   {"C": -37.8338348241, "H": -0.499321232652, "N": -54.5732824171, "O": -75.0424612698,
                        "S": -398.081452756, "F": -99.6949027491, "Cl": -460.116722912}
SELF_ENERGY_APPROX = {k: SELF_ENERGY_APPROX[v] for k, v in zip([6, 1, 7, 8, 16, 9, 17], ["C", "H", "N", "O", "S", "F", "Cl"])}
SELF_ENERGY_APPROX[0] = 0
# Only the entries for a dataset's possible_species are used (CHNO for ani1x, CHNOSFCl for ani2x).


def load_db(db_info, en_name, force_name, seed, anidata_location, n_workers, use_ccx_subset, species_key, possible_species):
    """
    Load the database.
    """

    from hippynn.databases.h5_pyanitools import PyAniFileDB

    # Ensure total energies loaded in float64.
    torch.set_default_dtype(torch.float64)

    # Load DB, ensuring CCX energy info is available if that subset is selected.
    CCX_EN_NAME = "ccsd(t)_cbs.energy"
    if use_ccx_subset and en_name != CCX_EN_NAME:
        db_info["targets"].append(CCX_EN_NAME) # note, this is in-place and affects the evaluator.
    database = PyAniFileDB(file=anidata_location, seed=seed, num_workers=n_workers, species_key=species_key, **db_info)
    if use_ccx_subset and en_name != CCX_EN_NAME:
        database.targets.remove(CCX_EN_NAME) # undo in-place addition

    # compute (approximate) atomization energy by subtracting self energies

    # Build a lookup tensor for self energies of the dataset's species
    max_z = max(possible_species) + 1  # +1 in case max Z is the last index
    lookup_table = torch.zeros(max_z, dtype=torch.float32)
    for z in possible_species:
        lookup_table[z] = SELF_ENERGY_APPROX[z]

    database.arr_dict[species_key] = database.arr_dict[species_key].long()

    self_energy = lookup_table[database.arr_dict[species_key]]
    self_energy = self_energy.sum(dim=1)
    database.arr_dict[en_name] = database.arr_dict[en_name] - self_energy
    kcalpmol = ase.units.kcal / ase.units.mol
    conversion = ase.units.Ha / kcalpmol
    database.arr_dict[en_name] = database.arr_dict[en_name].float() * conversion

    if force_name in database.arr_dict:
        database.arr_dict[force_name] = database.arr_dict[force_name].float() * conversion
    torch.set_default_dtype(torch.float32)

    # Drop indices where computed energy not retrieved.
    if use_ccx_subset:
        filter_name = CCX_EN_NAME
    else:
        filter_name = en_name
    found_indices = ~torch.isnan(database.arr_dict[filter_name])
    database.arr_dict = {k: v[found_indices] for k, v in database.arr_dict.items()}
    database.make_trainvalidtest_split(test_size=0.1, valid_size=0.1)

    return database


def setup_experiment(training_modules, device, batch_size, init_lr, patience, max_epochs, stopping_key):
    """
    Set up the training run.
    """
    from hippynn.experiment.controllers import RaiseBatchSizeOnPlateau, PatienceController

    optimizer = torch.optim.Adam(training_modules.model.parameters(), lr=init_lr)
    scheduler = RaiseBatchSizeOnPlateau(
        optimizer=optimizer,
        max_batch_size=batch_size,
        patience=patience,
        factor=0.5,
    )

    controller = PatienceController(
        optimizer=optimizer,
        scheduler=scheduler,
        batch_size=batch_size,
        eval_batch_size=batch_size,
        max_epochs=max_epochs,
        stopping_key=stopping_key,
        termination_patience=2 * patience,
    )

    setup_params = hippynn.experiment.SetupParams(
        controller=controller,
        device=device,
    )
    return setup_params


ANI1X_DSETS_KEYS = [
    "hf_tz.energy",
    "coordinates",
    "tpno_ccsd(t)_dz.corr_energy",
    "wb97x_dz.hirshfeld_charges",
    "wb97x_tz.mbis_charges",
    "wb97x_tz.forces",
    "mp2_tz.corr_energy",
    "npno_ccsd(t)_tz.corr_energy",
    "wb97x_tz.mbis_volumes",
    "wb97x_tz.energy",
    "wb97x_tz.dipole",
    "wb97x_tz.mbis_octupoles",
    "wb97x_tz.mbis_quadrupoles",
    "mp2_qz.corr_energy",
    "wb97x_tz.mbis_dipoles",
    "wb97x_dz.cm5_charges",
    "path",
    "atomic_numbers",
    "hf_qz.energy",
    "mp2_dz.corr_energy",
    "wb97x_dz.dipole",
    "npno_ccsd(t)_dz.corr_energy",
    "wb97x_dz.energy",
    "hf_dz.energy",
    "wb97x_dz.quadrupole",
    "ccsd(t)_cbs.energy",
    "wb97x_dz.forces",
]

AVAIL_METHODS = ["hf", "wb97x", "ccsd(t)", "mp2"]
AVAIL_BASIS = ["dz", "tz", "qz", "cbs"]

# Dataset-specific key names and species.
# The ANI-2x file only contains wB97X/6-31G* data (equivalent to "wb97x_dz" in ANI-1x).
DATASET_PRESETS = {
    "ani1x": dict(species_key="atomic_numbers", possible_species=[0, 1, 6, 7, 8]),
    "ani2x": dict(
        species_key="species",
        possible_species=[0, 1, 6, 7, 8, 9, 16, 17],
        en_name="energies",
        force_name="forces",
    ),
}


def get_data_names(dataset, qm_method, basis_set, force_training):
    preset = DATASET_PRESETS[dataset]
    if "en_name" in preset:
        if (qm_method, basis_set) != ("wb97x", "dz"):
            print(f"Warning: dataset '{dataset}' only has wb97x_dz data; ignoring qm_method/basis_set arguments.")
        return preset["en_name"], preset["force_name"]

    assert qm_method in AVAIL_METHODS, f"Method not found: {qm_method}"
    assert basis_set in AVAIL_BASIS, f"Basis set not found: {basis_set}"
    data_spec = f"{qm_method}_{basis_set}"
    en_name = f"{data_spec}.energy"
    force_name = f"{data_spec}.forces"
    assert en_name in ANI1X_DSETS_KEYS, f"Method-basis combination not available: {data_spec}"
    if force_training:
        assert f"{data_spec}.forces" in ANI1X_DSETS_KEYS, f"Force training not available for data spec: {data_spec}"
    return en_name, force_name


def main(args):
    torch.manual_seed(args.seed)
    if args.use_gpu:
        if torch.cuda.is_available():
            torch.cuda.set_device(args.gpu)
            device = args.gpu
        elif torch.mps.is_available():
            device = "mps"
        else:
            device = None
    else:
        device = None
    torch.set_default_dtype(torch.float32)

    hippynn.settings.WARN_LOW_DISTANCES = False
    if not args.progress:
        hippynn.settings.PROGRESS = None

    preset = DATASET_PRESETS[args.dataset]
    if args.use_ccx_subset:
        assert args.dataset == "ani1x", "The ANI-1ccx subset is only available with the ani1x dataset."

    netname = f"{args.tag}_GPU{args.gpu}"
    network_parameters = {
        "possible_species": preset["possible_species"],
        "n_features": args.n_features,
        "n_sensitivities": args.n_sensitivities,
        "dist_soft_min": args.lower_cutoff,
        "dist_soft_max": args.cutoff_distance - 0.5,
        "dist_hard_max": args.cutoff_distance,
        "n_interaction_layers": args.n_interactions,
        "n_atom_layers": args.n_atom_layers,
    }

    with hippynn.tools.active_directory(netname):
        with hippynn.tools.log_terminal("training_log.txt", "wt"):
            network, henergy, force = make_model(
                network_parameters,
                tensor_model=args.tensor_model,
                tensor_order=args.tensor_order,
                tensor_factors=args.tensor_factors,
                atomization_consistent=args.atomization_consistent,
                species_key=preset["species_key"],
            )

            en_name, force_name = get_data_names(args.dataset, args.qm_method, args.basis_set, args.force_training)

            henergy.mol_energy.db_name = en_name
            force.db_name = force_name

            validation_losses = make_loss(
                network, henergy, force, force_training=args.force_training, l2_weight=args.l2_weight
            )

            train_loss = validation_losses["LossTotal"]

            from hippynn.experiment import assemble_for_training

            training_modules, db_info = assemble_for_training(train_loss, validation_losses)

            database = load_db(
                db_info,
                en_name,
                force_name,
                n_workers=args.n_workers,
                seed=args.seed,
                anidata_location=args.anidata_location,
                use_ccx_subset=args.use_ccx_subset,
                species_key=preset["species_key"],
                possible_species=preset["possible_species"],
            )

            from hippynn.pretraining import hierarchical_energy_initialization

            hierarchical_energy_initialization(henergy, database, trainable_after=False)

            patience = args.patience
            if args.use_ccx_subset:
                patience *= 4

            setup_params = setup_experiment(
                training_modules,
                device=device,
                batch_size=args.batch_size,
                init_lr=args.init_lr,
                patience=patience,
                max_epochs=args.max_epochs,
                stopping_key=args.stopping_key,
            )

            if args.profile:
                from hippynn.experiment import setup_and_profile
                
                setup_and_profile(
                    training_modules=training_modules,
                    database=database,
                    setup_params=setup_params,
                    trace_file="profile_trace.json",
                )
            else:
                from hippynn.experiment import setup_and_train
                
                setup_and_train(
                    training_modules=training_modules,
                    database=database,
                    setup_params=setup_params,
                )
            

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    from argparse import BooleanOptionalAction

    parser.add_argument("--tag", type=str, default="TEST_MODEL_ANI1X", help="name for run")
    parser.add_argument("--gpu", type=int, default=0, help="which GPU to run on, if any")
    parser.add_argument(
        "--use-gpu",
        action=BooleanOptionalAction,
        default=torch.cuda.is_available() or torch.mps.is_available(),
        help="Whether to use a GPU (CUDA or MPS). Defaults to whether one is available.",
    )

    parser.add_argument("--seed", type=int, default=0, help="random seed for init and split")

    parser.add_argument("--n_interactions", type=int, default=2)
    parser.add_argument("--n_atom_layers", type=int, default=3)
    parser.add_argument("--n_features", type=int, default=128)
    parser.add_argument("--n_sensitivities", type=int, default=20)
    parser.add_argument("--cutoff_distance", type=float, default=6.5)
    parser.add_argument("--lower_cutoff", type=float, default=0.75, help="Where to initialize the shortest distance sensitivity")
    parser.add_argument(
        "--tensor_model",
        type=str.upper,
        default="HOP",
        choices=["HOP", "TS", "NONE"],
        help="Which tensor architecture to use.  Choices are 'HOP' for HIP-HOP-NN, "
        "'TS' for HIP-NN-TS, and 'NONE' for vanilla HIP-NN'. "
        "If tensor_order==0 then vanilla HIP-NN will "
        "be used regardless.",
    )
    parser.add_argument("--tensor_order", type=int, default=3, help="tensor order $\\ell$")
    parser.add_argument("--tensor_factors", type=int, default=4, help="number of factors used (in HIP-HOP-NN only)")
    parser.add_argument(
        "--atomization_consistent",
        action=BooleanOptionalAction,
        default=False,
        help="Use AtomizationEnergyNode instead of HEnergyNode for the energy.",
    )

    parser.add_argument(
        "--dataset",
        type=str.lower,
        default="ani1x",
        choices=list(DATASET_PRESETS),
        help="Which dataset format `anidata_location` points to.",
    )
    parser.add_argument("--anidata_location", type=str, default="../../../datasets/ani1x_release/ani1x-release.h5")
    parser.add_argument("--qm_method", type=str, default="wb97x")
    parser.add_argument("--basis_set", type=str, default="dz")
    parser.add_argument("--profile", action="store_true", help="Run profiler instead of full training")
    parser.add_argument("--force_training", action=BooleanOptionalAction, default=True, help="Use force training.")

    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--init_lr", type=float, default=1e-4)
    parser.add_argument("--l2_weight", type=float, default=1e-6, help="Loss weight for L2 regularization of the network.")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--max_epochs", type=int, default=500)
    parser.add_argument("--stopping_key", type=str, default="T-RMSE")

    parser.add_argument(
        "--use_ccx_subset",
        type=bool,
        default=False,
        help="Train only to configurations from the ANI-1ccx subset."
        " Note that this will still use the energies using the `qm_method` argument."
        " *Note!* This argument will multiply the patience by a factor of 4.",
    )

    parser.add_argument("--progress", action=BooleanOptionalAction, default=True, help="Whether to use progress bars.")
    parser.add_argument("--n_workers", type=int, default=2, help="workers for pytorch dataloaders")
    args = parser.parse_args()

    main(args)
