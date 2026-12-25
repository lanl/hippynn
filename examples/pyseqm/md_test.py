import torch

torch.manual_seed(0)

from seqm.seqm_functions.constants import Constants
from seqm.Molecule import Molecule
from seqm.MolecularDynamics import Molecular_Dynamics_Basic, Molecular_Dynamics_Langevin, XL_BOMD
from hippynn.interfaces.pyseqm_interface.gen_par import gen_par

model_file = "./TEST1/experiment_structure.pt"
state_file = "./TEST1/best_checkpoint.pt"
par_atom_node_name = "SEQM_Atom_Params"
seqm_node_name = "SEQM_Energy"

torch.set_default_dtype(torch.float64)
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

species = torch.as_tensor([[8, 6, 1, 1], [8, 6, 1, 1]], dtype=torch.int64, device=device)[:1]

# optimized structure from test3_hippynn.py
coordinates = torch.tensor(
    [
        [
            [0.014497970281389074, 3.208059797520201e-05, -1.0697192468126102e-07],
            [1.3364260161590171, -3.26283382508022e-05, 8.510168803526663e-07],
            [1.7576599286132542, 1.0395080227523756, -5.348699492766755e-07],
            [1.757558154681721, -1.039614513603968, 2.8473584469483316e-06],
        ],
        [
            [0.014497970281389074, 3.208059797520201e-05, -1.0697192468126102e-07],
            [1.3364260161590171, -3.26283382508022e-05, 8.510168803526663e-07],
            [1.7576599286132542, 1.0395080227523756, -5.348699492766755e-07],
            [1.757558154681721, -1.039614513603968, 2.8473584469483316e-06],
        ],
    ],
    device=device,
)[:1]


const = Constants().to(device)
# may need to add scaling factor for length and energy on const, check constants.py

from hippynn.experiment.checkpoints import load_checkpoint

model = load_checkpoint(model_file, state_file)["training_modules"][0].to(device)

seqm_parameters0 = model.node_from_name(seqm_node_name).torch_module.energy.seqm_parameters
del model

# elements = [0]+sorted(set(species.reshape(-1).tolist()))
seqm_parameters = {
    "method": seqm_parameters0["method"],  # AM1, MNDO, PM#
    "scf_eps": 1.0e-6,  # unit eV, change of electric energy, as nuclear energy doesnt' change during SCF
    "scf_converger": [2, 0.0],  # converger used for scf loop
    # [0, 0.1], [0, alpha] constant mixing, P = alpha*P + (1.0-alpha)*Pnew
    # [1], adaptive mixing
    # [2], adaptive mixing, then pulay
    "sp2": [False, 1.0e-5],  # whether to use sp2 algorithm in scf loop,
    # [True, eps] or [False], eps for SP2 conve criteria
    "elements": seqm_parameters0["elements"],  # [0,1,6,8],
    "learned": seqm_parameters0["learned"],  # learned parameters name list, e.g ['U_ss']
    "parameter_file_dir": seqm_parameters0["parameter_file_dir"],  # file directory for other required parameters
    "pair_outer_cutoff": 1.0e10,  # consistent with the unit on coordinates
}

print(seqm_parameters)

leared_par_generator = gen_par(model_file, state_file, par_atom_node_name, seqm_node_name, device)


dt = 0.1
N = 10
output = {"molid": [0], "prefix": "md", "print every": 1, "xyz": 10}
md0 = Molecular_Dynamics_Basic(seqm_parameters, timestep=dt, Temp=300.0, output=output).to(device)
md1 = Molecular_Dynamics_Langevin(
    damp=100.0, seqm_parameters=seqm_parameters, timestep=dt, Temp=300.0, output=output
).to(device)
md2 = XL_BOMD(
    xl_bomd_params={"k": 9}, seqm_parameters=seqm_parameters, timestep=dt, Temp=300.0, output=output
).to(device)

# Each run updates the coordinates and velocities in molecule, and the next run continues from them.
# The first run draws the velocities for Temp.
# PYSEQM's forces are for the energy relative to isolated atoms, which also depends on the learned parameters.
# So molecule.Hf plus the kinetic energy is conserved in the first run, and the printed E(total) is not.
molecule = Molecule(const, seqm_parameters, coordinates, species, learned_parameters=leared_par_generator).to(device)
for md in md0, md1, md2:
    md.run(molecule, N, learned_parameters=leared_par_generator, remove_com=("linear", 1))
