"""
Load a dataset without knowing its format, and look at what it contains.

Give the path to a file or a directory with npz, npy, h5, ASE, or SNAP json files. The default is
the ANI-Al dataset from https://github.com/atomistic-ml/ani-al, see ani_aluminum_example.py. For example:

    python load_any_database.py ../../datasets/qm7_processed --name data-qm7 --keys Z R T F
"""

import argparse

from hippynn.databases import load_database

parser = argparse.ArgumentParser()
parser.add_argument("path", nargs="?", default="../../datasets/ani-al/data")
parser.add_argument("--name", help="Beginning of the filenames, for npy files")
parser.add_argument("--keys", nargs=4, default=[None] * 4, help="Names of species, coordinates, energies, and forces")
args = parser.parse_args()

names = dict(zip(("species_key", "coordinates_key", "energies_key", "forces_key"), args.keys, strict=True))
database = load_database(args.path, name=args.name, test_size=0.1, valid_size=0.1, **names)

print("Class:", type(database).__name__)
print("Inputs:", database.inputs)
print("Targets:", database.targets)
species = database.splits["train"][database.inputs[1]]
print("Elements:", species.unique().tolist())
print("Largest number of atoms:", (species != 0).sum(dim=1).max().item())
