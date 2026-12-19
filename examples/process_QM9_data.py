"""
This script is meant for preprocessing the QM9 dataset:

Ramakrishnan, R., Dral, P., Rupp, M. et al. Quantum chemistry structures and properties of 134 kilo molecules.
Sci Data 1, 140022 (2014). https://doi.org/10.1038/sdata.2014.22

To run this script you will need to download a few things from the QM9 dataset,
and place them in a new folder `../../datasets/qm9_data_files/`. The items needed are:

1) `qm9_data_files/dsgdb9nsd.xyz.tar.bz2` - The main file, a tarball which contains inside it the properties for each molecule.
2) `qm9_data_files/uncharacterized.txt` - A list of molecules which failed a consistency check in the data generation process.
   These are usually excluded from machine learning analyses.
3) `qm9_data_files/atomref.txt` - Reference atom values for different types of energy calculations.

These files can be found at: https://doi.org/10.6084/m9.figshare.978904

Requirements: numpy, ase, and tqdm.

Run this script using the command:

    python process_QM9_data.py

The script takes a few minutes to run.
When complete, you should now have a file called `../../datasets/qm9_data_files/qm9_for_hippynn.npz`,
containing:

- `R`: positions (Angstrom), zero-padded to 29 atoms
- `Z`: atomic numbers, zero-padded
- `c`: Mulliken partial charges (elementary charge), zero-padded
- `E_at`: atomization energy computed from `U_0` and `atomref.txt` (kcal/mol)
- every other QM9 property in its original units (see the QM9 paper), with `U_0` and `U` converted to kcal/mol.
  Note that `mu` is the magnitude of the dipole moment, in Debye.
"""

import argparse
import io
import tarfile
from pathlib import Path

import numpy as np
import ase.data
import ase.io
from tqdm.auto import tqdm

from hippynn.tools import pad_np_array_to_length_with_zeros as pad_np

# Locations
SAVE_NAME = "qm9_for_hippynn.npz"
DATA_DIR = "../../datasets/qm9_data_files"

# Constants!
HARTREE_TO_KCAL = 627.50947406
# Names of the values on the second line of each QM9 xyz file. The first is the literal tag "gdb".
QM9_COLNAMES = ["gdb_tag", "i", "A", "B", "C", "mu", "alpha", "e_homo", "e_lumo", "e_gap", "E_R2", "zpve", "U_0", "U", "H", "G", "C_v"]
SKIP_COLNAMES = ["gdb_tag", "i"]


def augment_value_line(string):
    """
    Changes the QM9 property line `a b c ...` into `name_a=a name_b=b ...`,
    and adds `Properties=` so that ase can parse the file as extended xyz.
    """
    string = string.replace("\t", " ")
    string = string.replace("  ", " ")
    sub_pieces = string.split(" ")
    sub_pieces.remove("\n")

    if len(sub_pieces) != len(QM9_COLNAMES):
        raise ValueError("bad properties!")

    sub_pieces = {name: value for name, value in zip(QM9_COLNAMES, sub_pieces, strict=True)}
    sub_pieces["Properties"] = "species:S:1:pos:R:3:charge:R:1"
    sub_pieces = [f"{name}={value}" for name, value in sub_pieces.items()]
    return " ".join(sub_pieces) + "\n"


def ase_read(tardata, file_):
    """Read a single molecule from the QM9 archive as an ase Atoms object, with properties in `atoms.info`."""
    with tardata.extractfile(file_) as data:
        iodata = io.TextIOWrapper(data)
        n_atoms = int(iodata.readline())
        # Keep only the header and atom lines; the trailing frequency/SMILES/InChI lines are not extxyz.
        lines = [f"{n_atoms}\n"] + iodata.readlines()[: n_atoms + 1]
    lines = [l.replace("*^", "e") for l in lines]  # Mathematica-style exponents
    lines[1] = augment_value_line(lines[1])
    return ase.io.read(io.StringIO("".join(lines)), format="extxyz", index=0)


def read_self_energies(file):
    """Return a lookup array of U(0 K) atom reference energies in kcal/mol, indexed by atomic number (Z=0 -> 0)."""
    with open(file, "r") as f:
        lines = f.readlines()
    self_energy = np.zeros(10)  # Up to F, Z=9.
    for line in lines[5:10]:  # Rows for H, C, N, O, F.
        pieces = line.split()
        symbol, u0 = pieces[0], float(pieces[2])
        self_energy[ase.data.atomic_numbers[symbol]] = u0 * HARTREE_TO_KCAL
    return self_energy


def read_drop_indices(file):
    """Return the QM9 indices of the molecules listed in `uncharacterized.txt`."""
    with open(file, "r") as f:
        lines = f.readlines()
    return [int(line.split()[0]) for line in lines[9:-1]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true", default=False, help="pass this flag to overwrite the existing file.")
    args = parser.parse_args()

    save_path = Path(DATA_DIR).joinpath(SAVE_NAME)
    if save_path.exists() and not args.overwrite:
        raise ValueError(f"Save path already exists! {save_path.resolve()}\n" f"To overwrite, pass argument --overwrite")

    # Read every file in the tar archive
    with tarfile.open(f"{DATA_DIR}/dsgdb9nsd.xyz.tar.bz2", "r") as tardata:
        files = tardata.getmembers()
        qm9_atoms = [ase_read(tardata, f) for f in tqdm(files, "reading qm9 files")]

    properties = {k: np.array([a.info[k] for a in qm9_atoms]) for k in QM9_COLNAMES if k not in SKIP_COLNAMES}

    # convert total energies to kcal/mol
    properties["U_0"] *= HARTREE_TO_KCAL
    properties["U"] *= HARTREE_TO_KCAL

    max_atoms = max(len(a) for a in qm9_atoms)
    data = {
        "R": np.stack([pad_np(a.positions, max_atoms, axis=0) for a in qm9_atoms]),
        "Z": np.stack([pad_np(a.numbers, max_atoms, axis=0) for a in qm9_atoms]),
        # ase stores the per-atom charge column in a SinglePointCalculator.
        "c": np.stack([pad_np(a.get_charges(), max_atoms, axis=0) for a in qm9_atoms]),
    }

    # Compute atomization energies using the self energies of each element
    self_energy = read_self_energies(f"{DATA_DIR}/atomref.txt")
    data["E_at"] = properties["U_0"] - self_energy[data["Z"]].sum(axis=1)
    data.update(properties)

    # Drop molecules with bad geometries according to QM9 authors
    qm9_index = np.array([a.info["i"] for a in qm9_atoms])
    drop_indices = read_drop_indices(f"{DATA_DIR}/uncharacterized.txt")
    mol_mask = ~np.isin(qm9_index, drop_indices)
    print("Total molecules:", len(mol_mask))
    print("After dropping outliers:", mol_mask.sum())
    data = {k: v[mol_mask] for k, v in data.items()}

    print("Constructed arrays:")
    for k, v in data.items():
        print(k, v.dtype, v.shape)

    np.savez(save_path, **data)
    print("All done!")
