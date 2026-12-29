# Working on hippynn

This describes how the code in hippynn is written, for people and coding agents who add to it. It is based on the
existing code, so when this file and a nearby module disagree, follow the module.

## Setup and commands

Needs Python 3.14 or later. Run these from the top of the repository:

```bash
pip install torch                                 # or a build for your GPU, see pytorch.org
pip install -e ".[tests]"                         # or ".[full]" for all optional packages
pytest                                            # all tests
pytest tests/test_run_nodes.py -k predictor       # one file, some tests
pytest -m "not slow"                              # without the slow ones
black -l 140 path/to/edited_file.py               # only the files you edit for your change
pip install ".[docs]" && cd docs && make html_all # documentation
```

The setting `HIPPYNN_USE_CUSTOM_KERNELS` chooses the implementation of message passing: `false` for plain pytorch, `auto` for the
fastest one available, or a name such as `numba`. Other settings are in `docs/source/user_guide/settings.rst`.

## Before you finish

These are the checks of the CI, in `.github/workflows/build.yml`:

1. `HIPPYNN_USE_CUSTOM_KERNELS=false pytest`
2. `HIPPYNN_USE_CUSTOM_KERNELS=true pytest tests/test_kernels_*.py tests/test_run_nodes.py tests/test_training.py`, with numba installed.
3. The documentation builds, if you changed it or a docstring.
4. `pytest tests/test_lammps_interface.py -rs`, if you changed pairs, forces or the LAMMPS interface.

Then read your own diff, and say which checks you ran, which were skipped, and why.

## Ask first

Coding agents need the approval of the person they work for before they:

- install or upgrade packages, or add a dependency
- push, open or comment on pull requests and issues, or publish anything
- start long trainings or download large datasets
- delete data, trained models or work which isn't their own
- break the loading of saved models, or change the results of a default

## The idea of the library

A model is a graph of nodes. A user describes what they want by its physics ("the force is the negative gradient of the energy"),
and the library works out which tensors that needs. New features should keep to this:

- **A new capability is usually a new node.** Computation goes into nodes and their modules, where it can be composed, trained,
  saved, and used from ASE and LAMMPS. Look for a node first, before a callback, a wrapper, a subclass of the trainer or a new command.
- **The short form works, and the long form is always possible.** `HEnergyNode("energy", network)` finds the indexers by itself.
  The same node also accepts its three tensors directly, for the cases that the search can't resolve.
- **Reuse what is in the graph.** Find the existing encoder, padding indexer and pair finder. Don't build a second one.
- **Losses are nodes too.** Combine them with arithmetic, such as `loss.MSELoss.of_node(energy) ** (1 / 2) + 1e-6 * loss.l2reg(network)`.
- **No parallel ways to do one thing.** Extend the class that has the job already. If a feature can't work for all children of a class,
  give it a class of its own with the same signature style.
- **Saved models keep loading.** See [Compatibility](#compatibility).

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
- Don't edit `versioneer.py`, `hippynn/_version.py`, or the generated `hippynn*.rst` in `docs/source/api_documentation` and `api_summary`.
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

## Style

- **Lines** are up to 140 characters. Indent with 4 spaces. Run `black -l 140` on the files that you deliberately edit for your change.
  Leave all other files as they are, and never reformat the whole repository.
- **Quotes** are double. Docstrings have three double quotes, with the text starting on the next line.
- **Blank lines:** two between classes and functions, one between methods. Within a function, blank lines separate steps.
- **Names:** `CamelCase` for classes, `snake_case` for the rest. Counts are `n_atoms`, `n_systems`, `n_features`, `n_target`.
  Distances are `dist_hard_max`, `dist_soft_min`. Pairs are `pair_first`, `pair_second`, `pair_dist`, `pair_coord`.
  "System" replaces the older "molecule". Physics symbols (`R`, `Z`, `chi`) are fine where a formula uses them.
- **No underscore functions.** Avoid hiding functions behind a leading underscore. Give each one a name that says what it does, and a clear
  reason to exist. If something isn't meant for users, don't import it at the higher levels.
- **Imports:** relative within the library, in the order standard library, third party, hippynn. An import inside of a function is for optional
  packages and cycles. Import modules under a descriptive name: `from ....layers import physics as physics_layers`.
- **Functions** are short, about 8 lines in the median. Split off a helper if two callers need it, or if it has a name that explains the step.
  A helper with one caller and no such name is better inline.
- **Classes** are for things with state or an interface. Use a function if there is neither.
- **Type hints** are welcome in databases, molecular dynamics and tools. Layers and nodes mostly go without them, and describe shapes in comments.
- **Strings** are formatted with f-strings.
- **Comments** explain why, or give the shape of a tensor or the formula of a line: `# Z' = (VSZ) + (WZ) + b`. `# Dev note:` marks an explanation
  for maintainers.
- `zip` gets `strict=True`.

### Errors and warnings

- Raise `ValueError`, `TypeError`, `KeyError` or a `NodeOperationError` on wrong input, as early as possible. Say what was given and what to do about it:
  `f"Distance cutoff ({existing_cutoff}) is set to less than pair finder distance ({cutoff_distance})..."`. `assert` is for internal consistency.
- Use `warnings.warn` if the result may surprise the user but is still valid. Don't warn about normal use.
- `print` is only for progress during training and loading, and respects `quiet`.
- Catch the exception that you expect. To add context, such as the node being built, use `error.add_note(...)` and `raise` the same error.
  Use `raise ... from` if a different type of error is more useful to the caller.

### Docstrings

```python
def compute_hipnn_q0(encoder, Z_Data, q_data, fit_dtype=torch.float64):
    """
    Mean atom-level target, such as charge, for each species. This is the least-squares fit of a constant per species.

    :param encoder: encoder of species to features (one-hot representation, probably)
    :param Z_Data: species data, shape (n_systems, n_atoms)
    :return: value per species as shape (n_targets, n_features_encoded); species absent from the data get zero.
    """
```

- One sentence on what it does, then `:param x:` and `:return:` fields. Give shapes and units where they matter.
- Public classes and functions have one. Small modules, expansion methods and private helpers can go without.
- Point to a paper with its key in `docs/source/refs.bib`, as in :cite:`key`.

## Units

Networks have no units of their own: they produce what they are trained on. A physical formula with a constant takes the constant as an argument
(`energy_conversion_factor`), and an interface takes the units of the model (`en_unit`, `dist_unit`). State the units of every default.

## Compatibility

- Renamed attributes and arguments keep their old name for a while, with `_DeprecatedNamesMixin` and `_DEPRECATED_NAMES`, or `warn_name_change`.
- Pickled models from before a change need `__setstate__` to supply what they lack.
- A new default which changes results goes under "Breaking changes" in the changelog, with the way to get the old behavior.
- New nodes with `AutoModule` work with `savegraph` and `loadgraph` without further code. Check that they do.

## Tests

- `tests/test_<subject>.py`, with plain functions named `test_<what is true>`. Shared pieces are fixtures in `conftest.py`.
  Imports of hippynn's parts can go inside of the test.
- Tests written with an AI assistant go in `tests/slop/`. Only a few excellent ones belong in the main suite.
  `pytest --ignore=tests/slop` runs the main suite alone. File names must differ from those in `tests/`.
- Test what the feature promises: a result that is known exactly, a symmetry, a conserved quantity, agreement between two ways to
  calculate it, a derivative against finite differences. Don't test how it is done, or the text of messages.
- Use `pytest.mark.parametrize` for variants, and `torch.testing.assert_close` for numbers, in double precision if the tolerance is tight.
- A bug fix comes with a test which fails without it.
- Tests take about a second. Slower ones are marked with `@pytest.mark.slow`. Tests which need a package or a GPU skip without it.
- `tests/test_build_nodes.py`, `tests/test_run_nodes.py` and `tests/test_serialization.py` cover all nodes, so add new nodes there.

## Documentation

- `docs/source/examples/<feature>.rst`: what it is for in one or two sentences, then a short example after `Example::`, then options and limits.
  Add it to `index.rst`. Pages are short, plain and mostly code.
- `docs/source/user_guide` explains concepts. `examples/` has complete scripts which run from the command line.
- Snippets in `custom_nodes.rst` come from the tests, so edit them there.
- `CHANGELOG.rst` gets an entry for each change that a user can notice, under Breaking changes, New Features, Improvements or Bug Fixes.
  Start with the name of the thing in double backticks, and say what a user can do now. One to three lines.

## Commits and pull requests

- One subject for each branch and pull request. Fixes to unrelated problems get their own.
- The first line of a commit says what changes, in the imperative: "Fix stress graph creation". The body says why, if that isn't clear.
- Pull requests go to `development`. Describe what changes for a user, how it was tested, and any change to results or saved models.
  Name the issue it solves, and say if an AI assistant wrote part of it.
- Remove what a change makes unused. Don't leave commented-out code or debugging prints.

## Common traps

- **Padded and flat atoms.** Shapes `(n_systems, n_atoms_max)` and `(n_atoms,)` can broadcast without an error. Check the `IdxType`.
  Blank atoms have species 0, and may not be last in a system.
- **Pair direction.** `pair_coord` is `R[pair_first] - R[pair_second]`. The wrong sign flips forces, while energies stay right.
- **Skipped tests.** Tests for GPUs, LAMMPS, PYSEQM and other optional packages skip if something is missing. Use `pytest -rs` to see which.
- **Double backpropagation.** Training to forces differentiates twice. A `detach()` or an in-place change can give wrong gradients.
- **Units.** `HippynnCalculator` assumes kcal/mol and Angstrom, unless `en_unit` and `dist_unit` are given.

## Things to avoid

- Wrapper objects that a user must create only to pass on to another object.
- Options that exist for one internal caller, and arguments which are accepted but ignored.
- New dependencies. An optional one needs a reason, and an import that can fail.
- Copies of a formula or a search that is already in `layers` or `graphs`.
- Changing global state (default dtype, working directory, random seed) without giving it back.
