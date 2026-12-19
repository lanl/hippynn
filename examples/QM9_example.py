"""
Example script for training HIP-NN to energies, forces, charges, and dipoles from the QM9 dataset.

For info on the dataset, see the following publication:
Ramakrishnan, R., Dral, P., Rupp, M. et al. Quantum chemistry structures and properties of 134 kilo molecules.
Sci Data 1, 140022 (2014). https://doi.org/10.1038/sdata.2014.22

Before running this script, produce the file `qm9_for_hippynn.npz` using `process_QM9_data.py`,
also located in this folder. That script contains further instructions for downloading the data.

The targets can be switched on and off with command line flags:

- `--energy`: atomization energy `E_at` (kcal/mol).
- `--forces`: QM9 geometries are relaxed minima, so the forces are taken to be zero (kcal/mol/Angstrom).
  This requires energy training, since the forces are the negative gradient of the energy.
- `--charges`: Mulliken partial charges `c` (elementary charge).
- `--dipole`: QM9 provides only the magnitude of the dipole, `mu`, in Debye. It is converted to
  e*Angstrom and compared to the magnitude of the dipole of the predicted charges.

For example, to train charges using only the dipole moment::

    python QM9_example.py --no-energy --dipole

"""

import argparse

import torch
import ase.units

import hippynn


def make_model(network_params, tensor_model, tensor_order, tensor_factors, atomization_consistent):
    """
    Build the model graph for energy, force, charge, and dipole prediction.

    If `atomization_consistent`, use `AtomizationEnergyNode` and `AtomizationChargeNode` instead of
    `HEnergyNode` and `HChargeNode`. These produce an energy and charges that are exactly zero for isolated atoms,
    consistent with atomization energies.

    Only the parts of the graph that are needed for the loss are kept when assembling the model for training.
    """
    from hippynn.graphs import inputs, networks, targets, physics

    if tensor_order == 0 or tensor_model == "NONE":
        net_class = networks.Hipnn
    elif tensor_model == "TS":
        net_class = {
            1: networks.HipnnVec,
            2: networks.HipnnQuad,
        }[tensor_order]
    elif tensor_model == "HOP":
        net_class = networks.HipHopnn
        network_params["l_max"] = tensor_order
        network_params["n_max"] = tensor_factors

    species = inputs.SpeciesNode(db_name="Z")
    positions = inputs.PositionsNode(db_name="R")
    network = net_class("hipnn_model", (species, positions), module_kwargs=network_params)

    if atomization_consistent:
        henergy = targets.AtomizationEnergyNode("HEnergy", network)
    else:
        henergy = targets.HEnergyNode("HEnergy", network)
    henergy.main_output.db_name = "E_at"  # The system energy.

    force = physics.GradientNode("forces", (henergy, positions), sign=-1)
    force.db_name = "F"

    if atomization_consistent:
        charges = targets.AtomizationChargeNode("HCharge", network)
    else:
        charges = targets.HChargeNode("HCharge", network)
    charges.atom_charges.db_name = "c"

    dipole = physics.DipoleNode("dipole", (charges, positions))
    dipole_magnitude = physics.VecMag("dipole_magnitude", dipole)
    dipole_magnitude.db_name = "mu"

    return network, henergy, force, charges, dipole_magnitude


def make_loss(
    network,
    henergy,
    force,
    charges,
    dipole_magnitude,
    energy,
    forces,
    charge,
    dipole,
    hier_weight,
    charge_weight,
    dipole_weight,
    charge_hier_weight,
    l2_weight,
):
    """
    Build the loss graph for the enabled targets.

    Each ``Weighted*`` term includes its weight factor, and ``LossTotal`` is their sum,
    so the ``Weighted*`` values show how much of the total each part contributes.

    The energy is regularized with the batch hierarchicality, which is computed over the whole batch.
    It is smaller than the per-system hierarchicality, so it needs a larger weight (roughly 30 times larger).
    The charges are regularized the same way whenever they are trained, directly or through the dipole.
    """
    from hippynn.graphs.nodes.loss import MSELoss, MAELoss, Rsq, l2reg

    if not (energy or forces or charge or dipole):
        raise ValueError("No targets enabled. Enable at least one of --energy, --forces, --charges, --dipole.")
    if forces and not energy:
        raise ValueError("Force training requires energy training (--energy).")

    losses = {}
    weighted = {} # we add these at the end os they log next to each other.

    if energy:
        losses["T-RMSE"] = MSELoss.of_node(henergy) ** (1 / 2)
        losses["T-MAE"] = MAELoss.of_node(henergy)
        losses["T-RSQ"] = Rsq.of_node(henergy)
        losses["T-Hier"] = henergy.batch_hier.pred
        weighted["WeightedT"] = losses["T-RMSE"] + losses["T-MAE"]  # Weight 1: other weights are relative to energy.
        weighted["WeightedT-Hier"] = hier_weight * losses["T-Hier"]

    if forces:
        # No R^2 here: the force targets are all zero, so they have no variance.
        losses["F-RMSE"] = MSELoss.of_node(force) ** (1 / 2)
        losses["F-MAE"] = MAELoss.of_node(force)
        weighted["WeightedF"] = losses["F-RMSE"] + losses["F-MAE"]  # Weight 1, as for energy.

    if charge:
        losses["Q-RMSE"] = MSELoss.of_node(charges) ** (1 / 2)
        losses["Q-MAE"] = MAELoss.of_node(charges)
        losses["Q-RSQ"] = Rsq.of_node(charges)
        weighted["WeightedQ"] = charge_weight * (losses["Q-RMSE"] + losses["Q-MAE"])

    if dipole:
        losses["D-RMSE"] = MSELoss.of_node(dipole_magnitude) ** (1 / 2)
        losses["D-MAE"] = MAELoss.of_node(dipole_magnitude)
        losses["D-RSQ"] = Rsq.of_node(dipole_magnitude)
        weighted["WeightedD"] = dipole_weight * (losses["D-RMSE"] + losses["D-MAE"])

    if charge or dipole:
        losses["Q-Hier"] = charges.batch_hier.pred
        weighted["WeightedQ-Hier"] = charge_hier_weight * losses["Q-Hier"]

    losses["L2Reg"] = l2reg(network)
    weighted["WeightedL2Reg"] = l2_weight * losses["L2Reg"]

    terms = list(weighted.values())
    loss_total = terms[0]
    for term in terms[1:]:
        loss_total = loss_total + term

    return {**losses, **weighted, "LossTotal": loss_total}


def load_db(db_info, qm9_location, seed, n_workers, subsample_fraction):
    """
    Load the database.
    """
    from hippynn.databases import NPZDatabase

    if not 0 < subsample_fraction <= 1:
        raise ValueError(f"subsample_fraction must be in (0, 1], got {subsample_fraction}")

    # allow_unfound: the forces are not stored in the file; they are added below.
    database = NPZDatabase(qm9_location, seed=seed, num_workers=n_workers, allow_unfound=True, **db_info)

    needed = set(db_info["inputs"] + db_info["targets"])
    if "F" in needed:
        # QM9 geometries are relaxed, so the forces are (approximately) zero.
        database.arr_dict["F"] = torch.zeros_like(database.arr_dict["R"])
    if "mu" in needed:
        # Convert dipole magnitude from Debye to e*Angstrom, the units of the dipole of the predicted charges.
        database.arr_dict["mu"] = database.arr_dict["mu"] * ase.units.Debye

    if subsample_fraction < 1:
        # Split off the molecules we don't use and drop them; the other splits are made from the rest.
        database.make_random_split("discarded", 1 - subsample_fraction)
        del database.splits["discarded"]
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
        device = None  # Let hippynn pick a device.
    torch.set_default_dtype(torch.float32)

    hippynn.settings.WARN_LOW_DISTANCES = False
    if not args.progress:
        hippynn.settings.PROGRESS = None

    netname = f"{args.tag}_GPU{args.gpu}" if args.use_gpu else f"{args.tag}_CPU"
    network_parameters = {
        "possible_species": [0, 1, 6, 7, 8, 9],  # Z values of the elements in QM9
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
            network, henergy, force, charges, dipole_magnitude = make_model(
                network_parameters,
                tensor_model=args.tensor_model,
                tensor_order=args.tensor_order,
                tensor_factors=args.tensor_factors,
                atomization_consistent=args.atomization_consistent,
            )

            validation_losses = make_loss(
                network,
                henergy,
                force,
                charges,
                dipole_magnitude,
                energy=args.energy,
                forces=args.forces,
                charge=args.charges,
                dipole=args.dipole,
                hier_weight=args.hier_weight,
                charge_weight=args.charge_weight,
                dipole_weight=args.dipole_weight,
                charge_hier_weight=args.charge_hier_weight,
                l2_weight=args.l2_weight,
            )
            train_loss = validation_losses["LossTotal"]

            from hippynn.experiment import assemble_for_training

            training_modules, db_info = assemble_for_training(train_loss, validation_losses)

            database = load_db(
                db_info,
                qm9_location=args.qm9_location,
                seed=args.seed,
                n_workers=args.n_workers,
                subsample_fraction=args.subsample_fraction,
            )

            if args.energy:
                # For AtomizationEnergyNode there is no E0 fit; only the layer decay is applied.
                from hippynn.pretraining import hierarchical_energy_initialization

                hierarchical_energy_initialization(henergy, database, trainable_after=False)

            if args.charges or args.dipole:
                # The non-interacting charges are fit only when charge data is loaded.
                # For AtomizationChargeNode there is no such fit; only the layer decay is applied.
                from hippynn.pretraining import hierarchical_charge_initialization

                hierarchical_charge_initialization(charges, database if args.charges else None, trainable_after=False)

            setup_params = setup_experiment(
                training_modules,
                device=device,
                batch_size=args.batch_size,
                init_lr=args.init_lr,
                patience=args.patience,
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

    parser.add_argument("--tag", type=str, default="TEST_MODEL_QM9", help="name for run")
    parser.add_argument("--gpu", type=int, default=0, help="which GPU to run on, if any")
    parser.add_argument(
        "--use-gpu",
        action=BooleanOptionalAction,
        default=torch.cuda.is_available() or torch.mps.is_available(),
        help="Whether to use a GPU (CUDA or MPS). Defaults to whether one is available.",
    )

    parser.add_argument("--seed", type=int, default=0, help="random seed for init, subsampling, and split")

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
        help="Use AtomizationEnergyNode and AtomizationChargeNode instead of HEnergyNode and HChargeNode.",
    )

    parser.add_argument("--qm9_location", type=str, default="../../datasets/qm9_data_files/qm9_for_hippynn.npz")
    parser.add_argument(
        "--subsample_fraction", type=float, default=1.0, help="Train on a random fraction of the molecules, for quick tests."
    )

    parser.add_argument("--energy", action=BooleanOptionalAction, default=True, help="Train to atomization energy.")
    parser.add_argument("--forces", action=BooleanOptionalAction, default=False, help="Train to (zero) forces.")
    parser.add_argument("--charges", action=BooleanOptionalAction, default=False, help="Train to Mulliken charges.")
    parser.add_argument("--dipole", action=BooleanOptionalAction, default=False, help="Train to dipole magnitude.")
    parser.add_argument(
        "--hier_weight", type=float, default=100.0, help="Loss weight for the batch hierarchicality of the energy."
    )
    parser.add_argument(
        "--charge_weight", type=float, default=1.0, help="Loss weight for charges (e) relative to energy (kcal/mol)."
    )
    parser.add_argument(
        "--dipole_weight", type=float, default=10.0, help="Loss weight for dipole (e*Angstrom) relative to energy (kcal/mol)."
    )
    parser.add_argument(
        "--charge_hier_weight",
        type=float,
        default=10.0,
        help="Loss weight for the batch hierarchicality of the charges, used when training charges or dipole.",
    )
    parser.add_argument("--l2_weight", type=float, default=1e-6, help="Loss weight for L2 regularization of the network.")

    parser.add_argument("--profile", action="store_true", help="Run profiler instead of full training")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--init_lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--max_epochs", type=int, default=500)
    parser.add_argument("--stopping_key", type=str, default="LossTotal")

    parser.add_argument("--progress", action=BooleanOptionalAction, default=True, help="Whether to use progress bars.")
    parser.add_argument("--n_workers", type=int, default=2, help="workers for pytorch dataloaders")
    args = parser.parse_args()

    main(args)
