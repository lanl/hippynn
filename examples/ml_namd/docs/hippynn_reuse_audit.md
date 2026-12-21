# HIPPYNN reuse audit

Addresses the review point: *"if a function/capability already exists in HIPPYNN, import it; do not
re-define it."* This records what the `ml_namd` pipeline reuses from HIPPYNN and confirms that nothing
re-implements a HIPPYNN primitive. Compiled from the modules' HIPPYNN imports (Dec 2026).

## What the pipeline imports from HIPPYNN (not re-implemented)

| Capability | HIPPYNN API | ml_namd modules that use it |
|---|---|---|
| Training loop | `hippynn.experiment.setup_training`, `train_model` | `training/unified_training.py` |
| Controllers, serialization, plotting | `hippynn.experiment.controllers`, `hippynn.experiment.serialization`, `hippynn.plotting` | `training/unified_training.py` |
| Model load (from a run dir) | `hippynn.experiment.serialization.load_model_from_cwd` | `data_generation/gen_modelA_inputs.py`, `fssh_mlip/predictor/hiphop_predictor_v3.py`, `fssh_mlip/predictor/multistate_ef_nacr_inference_hiphop.py`, `nve_mlip/pyseqm_hippynn_md.py` |
| Graph assembly / pruning | `hippynn.graphs.GraphModule`, `IdxType`, `inputs`, `networks`, `physics`, `targets`, `graphs.nodes.base`, `graphs.nodes.excited` | `training/unified_training.py`, the coupling heads, the predictors, the inference CLIs |
| Loss machinery | `hippynn.graphs.loss`, `graphs.nodes.base.SingleNode`, `graphs.indextypes.reduce_funcs.elementwise_compare_reduce` | `training/unified_training.py`, `training/joint_state_nacr_loss.py` |
| Symmetric pair-coefficient layer | `hippynn.layers.targets.HBondSymmetric` | the `DirectScaledNACR{,V2,V3}` heads |
| Run-dir context | `hippynn.tools.active_directory` | the predictors, the inference CLIs, the NVE runner |

The training loop and the loss primitives in particular are HIPPYNN's — `unified_training.py` calls
`setup_training`/`train_model` rather than carrying its own epoch loop, and the losses are HIPPYNN
`Loss` nodes.

## What is genuinely new (correctly NOT taken from HIPPYNN)

These are the project's scientific contribution, layered on HIPPYNN's node/layer/experiment API:

- **The scaled-NACR coupling heads** (`training/direct_nacr_head.py`, v1/v2/v3): an equivariant
  per-atom dENACR vector assembled from the gradient-difference vectors (GDV) and geometry, with a
  zero-initialized per-frame energy-gap gate (`gate = 1 + MLP(gap)`). Built as HIPPYNN graph
  Nodes/Layers and reusing `HBondSymmetric` for the edge coefficients; the assembly and the gate are new.
- **`training/joint_state_nacr_loss.py`** — the per-state phaseless/joint coupling loss (a pure-torch
  core wrapped in a HIPPYNN `Loss` node).
- **`fssh_mlip/hippynn_fssh.py`** — the PySEQM electronic-structure adapter and the GPU-vectorized
  `_phase_match`; **`modelb_composed_predictor.py`** — the composed A->B evaluation.
- **`data_generation/gen_modelA_inputs.py`** — genA (teacher-forcing Model B on Model A's predicted
  GDV/GAP).
- **`analysis/harvest_core.py` + the harvesters** — FSSH-ensemble population statistics.

## Finding

Every model-touching module builds on HIPPYNN for model loading, graph assembly, training, and loss;
no HIPPYNN primitive is re-implemented in `ml_namd`. No import swaps were required by this audit. The
custom modules listed above are new nonadiabatic-dynamics / coupling logic appropriately built on
HIPPYNN's public API, not duplicates of it.
