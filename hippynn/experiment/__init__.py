"""

Functions for training.

"""
import warnings

from .. import settings

if settings.DEBUG_EXPERIMENT:
    warnings.warn("Printing debug info for experiment subpackage! Output will be verbose.")


def _debprint(*args, **kwargs):
    if settings.DEBUG_EXPERIMENT:
        print("Experiment:", *args, **kwargs)
    else:
        pass


from . import controllers
from . import evaluator
from . import metric_tracker
from . import assembly
from . import checkpoints
from . import routines

from .assembly import assemble_for_training
from .checkup import check_up
from .routines import setup_and_train, setup_and_profile, setup_training, train_model, test_model, SetupParams
from .checkpoints import load_checkpoint, load_checkpoint_from_active_directory, load_model_from_active_directory
from .checkpoints import load_checkpoint_from_cwd, load_model_from_cwd  # deprecated names

__all__ = ["assemble_for_training", "check_up", "setup_and_train", "setup_and_profile", "setup_training", "train_model", "test_model", "SetupParams",
           "load_checkpoint", "load_checkpoint_from_active_directory", "load_model_from_active_directory",
           "load_checkpoint_from_cwd", "load_model_from_cwd"]

try:
    from .lightning_trainer import HippynnLightningModule
    __all__ += ["HippynnLightningModule"]
except ImportError:
    pass
