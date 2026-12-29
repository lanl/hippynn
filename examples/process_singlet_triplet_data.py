"""
This script prepares the data for singlet_triplet_model.py.

The dataset contains singlet and triplet energies and forces of organic molecules, see
Sifain et al., Chem. Sci. 12, 10207 (2021).
Download and unzip STdata.zip from https://doi.org/10.6084/m9.figshare.14736570

The dataset has separate files for the geometries sampled around the singlet and
the triplet minima. Here they are combined into one database, along with the
excitation energy and forces, which are the triplet values minus the singlet values.
Energies are atomization energies in kcal/mol, and forces are in kcal/mol/Angstrom.
"""

import argparse
import os

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--source", type=str, default="STdata/train", help="directory with the downloaded .npy files")
parser.add_argument(
    "--output", type=str, default="../../datasets/singlet_triplet", help="directory for the processed files"
)
parser.add_argument("--name", type=str, default="singlet_triplet-", help="prefix for the processed files")
args = parser.parse_args()


def load(key):
    """Load an array for the geometries around both minima."""
    return np.concatenate(
        [np.load(os.path.join(args.source, f"opt-{geometry}_{key}.npy")) for geometry in ("singlet", "triplet")]
    )


def save(key, array):
    np.save(os.path.join(args.output, f"{args.name}{key}.npy"), array)
    print(key, array.shape, array.dtype)


os.makedirs(args.output, exist_ok=True)

# The species and positions are the same in the singlet and triplet files.
save("Z", load("singlet_Z").astype(np.int64))
save("R", load("singlet_R").astype(np.float32))

# The arrays called "Grad" contain forces, i.e. the negative gradient of the energy.
for key, excitation_key in (("T", "excitation_energy"), ("Grad", "excitation_Grad")):
    singlet, triplet = load(f"singlet_{key}"), load(f"triplet_{key}")
    if key == "T":
        singlet, triplet = singlet[:, None], triplet[:, None]
    save(f"singlet_{key}", singlet.astype(np.float32))
    save(f"triplet_{key}", triplet.astype(np.float32))
    save(excitation_key, (triplet - singlet).astype(np.float32))
