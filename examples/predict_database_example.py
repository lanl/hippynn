"""
Predict for a database which reads its arrays from the disk for each batch.

Before running this script, run `barebones.py` to train a model to QM7.
That example describes where to get the data.

QM7 is small enough to be loaded at once. The same approach works for datasets which are larger than the memory.
"""

import numpy as np
import torch

import hippynn
from hippynn.experiment import load_model_from_active_directory
from hippynn.graphs import Predictor

# These arrays stay on the disk until a part of them is used.
files = {name: np.load(f"../../datasets/qm7_processed/data-qm7{name}.npy", mmap_mode="r") for name in ("Z", "R", "T")}


class DiskDatabase(hippynn.databases.Database):
    """
    Only the energies are in memory, and the splits have the indices of their systems.
    """

    def make_generator(self, split_name, evaluation_mode, batch_size=None, subsample=False):
        for indices in self.splits[split_name]["indices"].split(batch_size):
            yield [torch.from_numpy(files[name][indices.numpy()]) for name in self.var_list]


with hippynn.tools.active_directory("TEST_BAREBONES_SCRIPT", create=False):
    model = load_model_from_active_directory(map_location="cpu")

# Use the same settings as for the training, to get the same split.
database = DiskDatabase(
    {"T": np.array(files["T"])},
    inputs=["Z", "R"],
    targets=["T"],
    test_size=0.1,
    valid_size=0.1,
    seed=2001,
    allow_unfound=True,
)

energy = model.unique_node_from_name("HEnergy").main_output
predictor = Predictor(model.input_nodes, [energy])
predictions = predictor.apply_to_database(database, batch_size=128)

print("Split   Systems   MAE (kcal/mol)")
for name, outputs in predictions.items():
    errors = outputs[energy] - database.splits[name]["T"].reshape(-1, 1)
    print(f"{name:<6}  {len(errors):>7}   {errors.abs().mean().item():>14.2f}")
