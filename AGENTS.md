# Working on hippynn

This describes how the code in hippynn is written, for people and coding agents who add to it. It is based on the
existing code, so when this file and a nearby module disagree, follow the module.

Each directory of the source code has its own `AGENTS.md`, and so do `tests` and `docs`. Read the one where you work, and those above it.
Skills, step-by-step guides for common jobs, are in `.claude/skills`.

New tests written by AI assistants go in `tests/slop/` by default, not in the main suite. Read `tests/AGENTS.md` for the details.

## Setup and commands

Needs Python 3.14 or later. Run these from the top of the repository:

```bash
pip install torch                                 # or a build for your GPU, see pytorch.org
pip install -e ".[tests]"                         # or ".[full]" for all optional packages
pytest                                            # the main suite
pytest --slop                                     # only the tests written by AI assistants, in tests/slop
pytest --backwards-compatibility                  # only the tests that load models from older versions
pytest tests/test_run_nodes.py -k predictor       # one file, some tests
pytest -m "not slow"                              # without the slow ones
pip install ".[docs]" && cd docs && make html_all # documentation
```

The setting `HIPPYNN_USE_CUSTOM_KERNELS` chooses the implementation of message passing: `false` for plain pytorch, `auto` for the
fastest one available, or a name such as `numba`. Other settings are in `docs/source/user_guide/settings.rst`.

## Before you finish

Run `black` on the files that you deliberately edit for your change. Leave all other files as they are, and never reformat the
whole repository.

Then run the checks of the CI, from `.github/workflows/build.yml`:

1. `HIPPYNN_USE_CUSTOM_KERNELS=false pytest`
2. `HIPPYNN_USE_CUSTOM_KERNELS=true pytest tests/test_kernels_*.py tests/test_run_nodes.py tests/test_training.py`, with numba installed.
3. The documentation builds, if you changed it or a docstring.
4. `pytest tests/test_lammps_interface.py -rs`, if you changed pairs, forces or the LAMMPS interface.
5. `HIPPYNN_USE_CUSTOM_KERNELS=false pytest --slop`

The CI doesn't load models from older versions. If you changed something that saved models depend on, such as a node, a layer or a
controller, also run `pytest --backwards-compatibility`.

For a quick check from end to end, train on QM7 with `examples/QM7_example.py`. It loads data, trains, saves, plots and predicts:

1. Get `qm7.mat` from http://quantum-machine.org/datasets/, and put it in `../datasets/qm7_processed`, next to the repository.
2. Run `examples/process_QM7_data.py` from inside of that folder. This needs scipy.
3. Set `max_epochs=10` in a copy of the example, and run it from the top of the repository. Don't commit the copy or the folder that it makes.

This takes about a minute and a half on a CPU. The best validation `T-MAE` starts near 15 kcal/mol, and usually ends below 5.

Finally, read your own diff, and say which checks you ran, which were skipped, and why.

What an agent may do without asking, such as installing packages, pushing, or starting long trainings, is up to the person who runs it.
Follow their instructions and settings.

## The idea of the library

A model is a graph of nodes. A user describes what they want by its physics ("the force is the negative gradient of the energy"),
and the library works out which tensors that needs. New features should keep to this:

- **A new capability is usually a new node, or a function that sets up a graph.** Computation goes into nodes and their modules, where it can
  be composed, trained, saved, and used from ASE and LAMMPS. If the nodes exist already, write a function that builds or changes a graph
  with them, such as `physics.setup_stressforce_nodes` or `make_ensemble`. Look for these first, before a callback, a wrapper, a subclass of
  the trainer or a new command.
- **The short form works, and the long form is always possible.** `HEnergyNode("energy", network)` finds the indexers by itself.
  The same node also accepts its three tensors directly, for the cases that the search can't resolve.
- **Reuse what is in the graph.** Find the existing encoder, padding indexer and pair finder. Don't build a second one.
- **Losses are nodes too.** Combine them with arithmetic, such as `loss.MSELoss.of_node(energy) ** (1 / 2) + 1e-6 * loss.l2reg(network)`.
- **No parallel ways to do one thing.** Extend the class that has the job already. If a feature can't work for all children of a class,
  give it a class of its own with the same signature style.
- **Saved models keep loading.** See [Compatibility](#compatibility).

## Style

- **Keep code lean.** Every new function, option or file needs a clear reason to exist, so reuse what's already there before adding more.
- **Names:** Counts are `n_atoms`, `n_systems`, `n_features`, `n_target`.
  Distances are `dist_hard_max`, `dist_soft_min`. Pairs are `pair_first`, `pair_second`, `pair_dist`, `pair_coord`.
  "System" replaces the older "molecule". Physics symbols (`R`, `Z`, `chi`) are fine where a formula uses them.
- **Minimize underscore functions.** Prefer plain names over a leading underscore. Give each function a name that says what it does.
  If something isn't meant for users, don't import it at the higher levels.
- **Imports:** relative within the library, in the order standard library, third party, hippynn. An import inside of a function is for optional
  packages and cycles. Import modules under a descriptive name: `from ....layers import physics as physics_layers`.
- **Functions** are short, about 8 lines in the median. Split off a helper if two callers need it, or if it has a name that explains the step.
  A helper with one caller and no such name is better inline.
- **Classes** are for things with state or an interface. Use a function if there is neither.
- **Type hints** are welcome in databases, molecular dynamics and tools. Layers and nodes mostly go without them, and describe shapes in comments.
- **Comments** explain why, or give the shape of a tensor or the formula of a line: `# Z' = (VSZ) + (WZ) + b`. `# Dev note:` marks an explanation
  for maintainers.
- `zip` gets `strict=True`.
- **Avoid `hasattr` and `getattr` for choosing what to do.** Usually there is a better way to identify what information is needed to define a branch. If all else fails, define an attribute with a default value, or a method, but these are last resorts.
- **Avoid early returns.** Build all outputs in the branches, and return once at the end.

### Errors and warnings

- Don't add an error check if the code would already raise without it. If it's going to fail, let it fail with its natural error.
- Raise an error for input that would otherwise fail silently, with a wrong result. Use `ValueError`, `TypeError`, `KeyError` or a
  `NodeOperationError`, and say what was given and what to do about it:
  `f"Distance cutoff ({existing_cutoff}) is set to less than pair finder distance ({cutoff_distance})..."`.
  `assert` is for internal consistency.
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

- The text starts on the line after the quotes. One sentence on what it does, then `:param x:` and `:return:` fields. Give shapes and units where they matter.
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

## Commits and pull requests

- One subject for each branch and pull request. Fixes to unrelated problems get their own.
- Pull requests go to `development`, with `.github/pull_request_template.md` filled in.
- Credit for an AI assistant goes in the commit authorship, such as a `Co-Authored-By:` line, and/or the pull request.
- Remove what a change makes unused.

## Debugging

- `GraphModule.print_structure()` lists the nodes of a model and the inputs of each one.
- `HIPPYNN_DEBUG_NODE_CREATION=true` prints how the parents of each node are found, and `HIPPYNN_DEBUG_AUTOINDEXING=true`
  prints the conversions between index types.
- `HIPPYNN_DEBUG_GRAPH_EXECUTION=true` prints each node as the model runs, with the shape and type of its output.
- `HIPPYNN_DEBUG_LOSS_BROADCAST=true` raises an error if the shapes in a loss don't match.

## Common traps

- **Padded and flat atoms.** Shapes `(n_systems, n_atoms_max)` and `(n_atoms,)` can broadcast without an error. Check the `IdxType`.
  Blank atoms have species 0, and may not be last in a system.
- **Pair direction.** `pair_coord` is `R[pair_first] - R[pair_second]`. The wrong sign flips forces, while energies stay right.
- **Skipped tests.** Tests for GPUs, LAMMPS, PYSEQM and other optional packages skip if something is missing. Use `pytest -rs` to see which.
- **Double backpropagation.** Training to forces differentiates twice. A `detach()` or an in-place change can give wrong gradients.
- **Units.** `HippynnCalculator` assumes kcal/mol and Angstrom, unless `en_unit` and `dist_unit` are given.

## Things to avoid

- Edits to `versioneer.py`, `hippynn/_version.py`, or the generated `hippynn*.rst` in `docs/source/api_documentation` and `api_summary`.
- Wrapper objects that a user must create only to pass on to another object.
- Options that exist for one internal caller, and arguments which are accepted but ignored.
- New dependencies. An optional one needs a reason, and an import that can fail.
- Copies of a formula or a search that is already in `layers` or `graphs`.
- Changing global state (default dtype, working directory, random seed) without giving it back.
