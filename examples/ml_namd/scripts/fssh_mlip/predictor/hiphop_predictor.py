#!/usr/bin/env python3
"""Backward-compat shim: ``HiphopPredictor`` is now an alias of ``HiphopPredictorV3``.

The standalone v2 predictor (``HiphopPredictor``) was superseded by ``HiphopPredictorV3``, which runs
v2 models identically (see that class's docstring) and adds the v3 gap-gated path. Nothing in the
repo imports the old class; this shim keeps ``from hiphop_predictor import HiphopPredictor`` working
by aliasing it to the v3 predictor. ``build_gdv_from_forces`` and the module constants are re-exported
from ``hiphop_predictor_v3`` (their single source). Do not add logic here.
"""
from hiphop_predictor_v3 import (  # noqa: F401
    HiphopPredictorV3 as HiphopPredictor,
    build_gdv_from_forces,
    DEFAULT_OFFSET,
    ALL_PAIRS,
    EXPECTED_SPECIES,
    N_ATOMS,
    MAX_STATE,
)
