# Source code of hippynn

This adds to the `AGENTS.md` at the top of the repository.

## Where things go

| Package | Content | May import |
|---|---|---|
| `tools.py`, `_settings_setup.py` | helpers and settings | nothing in hippynn, except settings |
| `custom_kernels` | fast message passing | tools |
| `layers`, `networks` | plain `torch.nn.Module`s on tensors. No nodes. | custom kernels, tools |
| `graphs` | nodes, index types, `GraphModule`, `Predictor`, operations on graphs (`gops.py`) | layers, networks |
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

## Layers

- `forward` takes tensors in the order (features or values, pair or atom indices, sizes), and returns a tensor or a tuple of tensors.
  A module with several outputs returns all of them. The node gives them names.
- Atom data are flat, with one row per real atom: `(n_atoms, n_features)`. Pairs are `(n_pairs, ...)`. A system-level scalar is `(n_systems, 1)`,
  so keep the last dimension. Padded forms such as `(n_systems, n_atoms_max, 3)` are for input and output, and index types convert them.
- Avoid loops over atoms, pairs or systems. Sum with `index_add_`, `indexers.MolSummer`, or `custom_kernels`.
- Pass `dtype=` and `device=` from an input when making a tensor. Constants are registered with `register_buffer`.
- Nothing may assume that a batch has any pairs.
- Hyperparameters are arguments of `__init__`, in plain types where possible, since they are saved as text by `savegraph`.
- Forces come from `autograd`. Custom derivatives need `gradcheck` and `gradgradcheck` tests, since training to forces takes second derivatives.

## Nodes

```python
class DipoleNode(AutoModule, ChargeMomentNode):
    """
    Compute the dipole of point charges.
    """

    auto_module_class = physics_layers.Dipole
    index_state = IdxType.Systems
```

- The name ends in `Node`. Loss nodes (`MSELoss`), pair finders (`OpenPairIndexer`) and networks (`Hipnn`) are the exceptions.
- Bases go from the specific to the general: tags, `ExpandParents`, `AutoModule`, then `SingleNode` or `MultiNode`.
- Class attributes describe the node: `input_names`, `output_names`, `output_index_states`, `main_output_name`, `auto_module_class`,
  `auto_module_kwargs`. Tuples are written without parentheses if they fit on one line.
- `input_names` match the arguments of the module's `forward`.
- Every output has an `IdxType`. Use `None` only if none of them applies.
- `__init__(self, name, parents, <settings>, module="auto", **kwargs)`: the name and parents come first, and `**kwargs` goes to `super().__init__`.
  Settings of the module go through `auto_module_kwargs` or `module_kwargs`.
- Nodes hold no tensors and do no math. If `__init__` computes something, it belongs in the module.
- Accept a node or one of its outputs. `node.main_output` works for both.

### Parent expansion

Methods with `@parent_expander.match(...)` turn what the user gives into what the module needs. Each takes one step:

```python
    @parent_expander.match(Charges)
    def expansion0(self, charges, *, purpose, **kwargs):
        return charges, find_unique_relative(charges, PositionsNode, why_desc=purpose)

    @parent_expander.match(Charges, PositionsNode)
    def expansion1(self, charges, positions, *, purpose, **kwargs):
        encoder, pidxer = acquire_encoding_padding((charges, positions), species_set=None, purpose=purpose)
        return charges, positions, pidxer

    parent_expander.assertlen(4)
    parent_expander.get_main_outputs()
    parent_expander.require_idx_states(IdxType.Atoms, IdxType.Atoms, None, None)
```

- Call them `expand0`, `expand1`, ... or `expansion0`, `expansion1`, ..., as in the rest of the file, in the order in which they apply.
  Give each its own name. A later method with the same name hides
  the earlier one from subclasses.
- Forms of a base class are applied before those of its subclass.
- Pass `why_desc=purpose` to searches, so that an error says which node was being built.
- End with `assertlen`, `get_main_outputs` and `require_idx_states`. The last one also converts between padded and flat forms.
- Match on tags such as `Charges`, so that other nodes which give charges work too.
- If the search finds several candidates, let it raise. The user can then pass the parents they mean.
