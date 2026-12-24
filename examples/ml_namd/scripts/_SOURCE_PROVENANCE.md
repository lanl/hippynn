# Script provenance

The scripts under `examples/ml_namd/scripts/` are the project's canonical MLIP-for-NAMD pipeline,
refactored for clarity and **de-duplicated for a production / public release** while preserving
numerical behavior. Every consolidation below was verified: trained Model A/B checkpoints still load
with bit-identical outputs, the composed FSSH driver runs end to end, the harvesters reproduce their
outputs exactly, and the per-IC hop seeding is unchanged.

| Folder | Stage |
|---|---|
| `training/` | Model A (energies + forces) and Model B (scaled NACR / dENACR) training + the coupling heads |
| `data_generation/` | reference-structure dataset generation + extraction + the genA pool builder |
| `fssh_mlip/` | FSSH@MLIP drivers (joint + composed A+B) + the `predictor/` bundle |
| `fssh_pyseqm/` | FSSH@PYSEQM reference driver + harvest utilities |
| `nve_mlip/` | NVE@MLIP runner (Model A driven) + excited-state optimizer + validation |
| `analysis/` | ensemble harvest / population utilities (+ shared `harvest_core`) |

## Notes on specific files
- `training/unified_training.py` — one config-driven script for BOTH Model A (`--train_energies
  --train_forces`) and Model B (`--train_scaled_nacrs`, `targeted_scaled_nacr_pairs = 12 13 23`). It
  trains through HIPPYNN (`hippynn.experiment.setup_training` / `train_model`); it does NOT roll its own
  training loop.
- `training/direct_nacr_head.py` — **all three scaled-NACR coupling-head versions in one module**: v1
  `DirectScaledNACR{Layer,Node}`, v2 `DirectScaledNACRV2{Layer,Node}` + `V2_MODES`, and v3 (production)
  `DirectScaledNACRV3{Layer,Node}` + `V3_MODES`. `direct_nacr_head_v2.py` / `direct_nacr_head_v3.py` are
  one-line re-export **shims** so checkpoints trained before the consolidation (which pickle those module
  names) still load — do not delete them.
- `training/joint_state_nacr_loss.py` — the joint per-state phase loss (a HIPPYNN Loss node); required at
  load time to unpickle any joint-loss Model B.
- `fssh_mlip/hippynn_fssh.py` — the FSSH engine (HIPPYNN electronic structure for PySEQM) with the
  GPU-vectorized `_phase_match`. It puts `../training` (the canonical heads + `unified_training`) and
  `fssh_mlip/predictor` on `sys.path`. `hippynn_fssh_composed.py` is the composed (Model A + Model B) adapter.
- `fssh_mlip/namd_batch.py` (joint), `namd_composed_batch.py` (composed A+B), `namd_composed_batch_perIC.py`
  (composed + per-IC `422+idx` seeding) — the batch runners; they share IC-load / Molecule-build / run
  scaffolding via `namd_common.py`. The perIC per-IC seeding monkeypatch lives only in that driver.
- `fssh_mlip/predictor/` — the predictor bundle the drivers import at runtime (`hiphop_predictor_v3`,
  `modelb_composed_predictor`, the `multistate_ef*` inference CLIs, and helper/test scripts). It no longer
  vendors copies of the training modules — those come from `../../training`. (This directory was previously
  `enol_ef_nacr_developer_handoff/src/`.)
- `analysis/harvest_core.py` — shared FSSH-ensemble primitives (h5 read, alive/survivor detection,
  per-state `|c|^2`) imported by all six harvesters (`analysis/harvest_{clean,topo,fssh_full}` and
  `fssh_pyseqm/{fixedN_harvest,survivors_ensemble,harvest_enol_ref}`); each harvester keeps its own CLI,
  normalization, and output schema.
- `fssh_pyseqm/run_fssh_ref.py` — the FSSH@PYSEQM reference driver (`run_fssh_ref_dc.py` = decoherence-
  on-hop variant; the reference uses `hamiltonian_fd` TDC + `decohere_on_hop=True`).
- `nve_mlip/pyseqm_hippynn_md.py` — the NVE@MLIP runner; `pyseqm_hippynn_optimize.py` relaxes an
  excited-state start geometry onto a chosen surface before NVE.

## HIPPYNN reuse
All model loading, graph assembly/pruning, the training loop, and the loss machinery come from HIPPYNN
(not re-implemented). See `../docs/hippynn_reuse_audit.md`.

Environment pins and dataset schema are documented in `../env/` and `../data_manifests/DATA_MANIFEST.md`.
