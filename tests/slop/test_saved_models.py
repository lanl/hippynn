"""
Test that models saved with older versions of hippynn can be loaded, and that their outputs are the same.

The models are made by ``make_saved_models.py``.
"""

from pathlib import Path

import pytest
import torch

from hippynn.experiment import load_checkpoint, load_model_from_active_directory
from hippynn.tools import active_directory

MODELS = sorted(path.parent for path in (Path(__file__).parents[3] / "saved_models").glob("*/*/values.pt"))

pytestmark = pytest.mark.filterwarnings("ignore")


def check_outputs(model, directory):
    values = torch.load(directory / "values.pt")
    outputs = list(model(*values["inputs"]))
    torch.testing.assert_close(outputs, list(values["outputs"]), rtol=1e-6, atol=1e-8, check_dtype=False)


@pytest.mark.parametrize("directory", MODELS, ids=lambda path: f"{path.parent.name}-{path.name}")
def test_saved_model(directory):
    if directory.name != "training":
        check_outputs(torch.load(directory / "model.pt", weights_only=False), directory)
        return

    with active_directory(directory, create=False):
        check_outputs(load_model_from_active_directory().double(), directory)
        load_checkpoint("experiment_structure.pt", "best_checkpoint.pt")
