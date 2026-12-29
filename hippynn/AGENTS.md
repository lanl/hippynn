# Source code of hippynn

This adds to the `AGENTS.md` at the top of the repository. Each package below has its own.

## Where things go

| Package | Content | May import |
|---|---|---|
| `tools.py`, `_settings_setup.py` | helpers and settings | nothing in hippynn, except settings |
| `custom_kernels` | fast message passing | tools |
| `layers`, `networks` | plain `torch.nn.Module`s on tensors. No nodes. | custom kernels, tools |
| `graphs` | nodes, index types, `GraphModule`, `Predictor`, operations on graphs (`gops.py`) | layers, networks |
| `serializer` | saves graphs as plain data | graphs |
| `databases` | one class for each storage format | tools |
| `experiment` | assembly, training loop, controllers, schedulers | graphs, databases |
| `interfaces` | ASE, LAMMPS, PYSEQM. Each imports its optional package. | all of the above |
| `molecular_dynamics`, `optimizer`, `plotting` | tools which use models | all of the above |

- A layer and its node live in files with matching names: `layers/physics/coulomb.py` and `graphs/nodes/physics/coulomb.py`.
- Add to an existing file if the subject fits. Most files hold several related classes, and few are over 500 lines.
- Export new classes in the `__init__.py` of the subpackage. Nodes are used as `physics.DipoleNode`, `targets.HEnergyNode`.
- `graphs/nodes/tags.py` holds empty classes that say what a node is (`Energies`, `Charges`, `PairIndexer`). It imports no nodes.
- Optional packages are imported in `hippynn/__init__.py` inside of `try: ... except ImportError: pass`, or in the function which needs them.
  `import hippynn` must work with only numpy and pytorch.
