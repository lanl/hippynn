"""
Check that a trained model obeys laws which hold for any energy.

Before running this script, run `barebones.py` to train a model to QM7.
That example describes where to get the data.
"""

import hippynn
from hippynn.experiment import check_up, load_model_from_active_directory

with hippynn.tools.active_directory("TEST_BAREBONES_SCRIPT", create=False):
    model = load_model_from_active_directory(map_location="cpu")

database = hippynn.databases.DirectoryDatabase(
    name="data-qm7",
    directory="../../datasets/qm7_processed",
    test_size=0.1,
    valid_size=0.1,
    seed=2001,
    inputs=["Z", "R"],
    targets=["T"],
)

energy = model.unique_node_from_name("HEnergy")
check_up(energy, database)
