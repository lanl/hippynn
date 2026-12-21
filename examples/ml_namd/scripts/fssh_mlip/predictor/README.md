# FSSH@MLIP predictor bundle

The modules the FSSH@MLIP drivers in `..` import at runtime. The drivers (`../hippynn_fssh.py`,
`../hippynn_fssh_composed.py`) put **this directory** and the canonical training dir
(`../../training/`) on `sys.path`, so:
- the predictor classes resolve from here, and
- `unified_training` and the `direct_nacr_head*` heads resolve from `../../training/` (the single
  canonical copy -- this bundle no longer vendors its own copies of the training modules).

## What the drivers import from here
- `hiphop_predictor_v3.HiphopPredictorV3` -- v3-capable predictor (auto-detects the GAP node; runs v2
  too); used by `../hippynn_fssh.py` (the joint / single-model path).
- `modelb_composed_predictor.ModelBComposedPredictor` -- the composed A->B predictor (frozen E+F Model A
  + decoupled NACR Model B); used by `../hippynn_fssh_composed.py`.
- Supporting inference / helper modules: `hiphop_predictor.py` (a shim aliasing `HiphopPredictor` to
  `HiphopPredictorV3`), `multistate_ef_nacr_inference_hiphop.py` (the E+F+NACR CLI) and
  `multistate_ef_inference_hiphop.py` (the E+F CLI, now a `--no-nacr` front-end over it), plus
  data/test utilities (`generate_gdv_data.py`, `iid_nact_rval.py`, `ood_nact_bvj.py`, `smoke_v3_joint.py`).

## Layout note
This directory was previously `enol_ef_nacr_developer_handoff/src/`; it was flattened to `predictor/`,
and the older vendored copies of the training modules were removed (they live once in `../../training/`).
Standalone CLIs/tools here that unpickle a model add `../../training/` to `sys.path` for the head
modules (or accept a `--head-dir ../../training`).
