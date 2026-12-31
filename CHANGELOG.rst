Breaking changes:
-----------------

- The minimum python version has been increased to 3.14, and the minimum pytorch version to 2.15.
- ``torch.jit.script`` is no longer used, as it is unsupported in python 3.14. The hidden
  ``_legacy_jit`` and ``_pytorch_jit`` custom kernel implementations have been removed.
- ``calculate_min_dists`` signature changed: ``dist_hard_max`` is now the second
  positional argument, and ``species_name``/``positions_name`` are now optional
  keyword arguments that are auto-detected if omitted. ``cell_name`` now also
  accepts ``True`` / ``False`` to control auto-detection of periodic boundaries, 
  and uses ``device_fallback`` if no device is supplied.
- Alterations to data after loading as a hippynn Database but prior to
  splitting the data (eg. as in the examples ani_aluminum_example\*.py, 
  ani1x_training.py, and \*SNAPExample.py) are be performed using 
  PyTorch rather than NumPy. 
- The hippynn Database object and any functions which return this object 
  now accept only an int or a torch.Generator for the ``seed`` argument. 
- The arguments on the MD objects LangevinDynamics and ASELangevinDynamics
  have changed slightly. 
- Refactoring of core node logic has changed the names for many attributes. 
  Most old names are still available and backwards compatibility with loading
  previously trained models is still being maintained, although
  you will likely see warnings when loading said models.
- ``calculate_rdf`` and ``calculate_adf`` in the ``molecular_dynamics`` subpackage
  now require the ``cells`` argument, since periodic boundary conditions are
  required. Passing ``cells=None`` raises a ``ValueError``.
- ``AutoKw`` and ``AutoNoKw`` are merged into ``AutoModule``, and
  ``definition_helpers`` is renamed to ``parent_expander``. The old names still
  import from ``hippynn.graphs.nodes.base`` with a deprecation warning.
- The ``hard_dist_cutoff`` argument of the open-boundary pair indexer is renamed
  to ``dist_hard_max``, matching the graph nodes. The old keyword is still
  accepted but does not emit a deprecation warning.
- ``ValueNode`` moved from ``nodes/base/base.py`` to its own
  ``nodes/base/value.py``. Import it from ``hippynn.graphs.nodes.base`` as before.
- The envsum custom kernel modules (``env_pytorch``, ``env_triton``, ``test_env``, etc.)
  moved to the ``hippynn.custom_kernels.env`` subpackage, along with ``autograd_wrapper``,
  whose ``_lock_device`` moved to ``hippynn.custom_kernels.utils``. ``calc_invariants`` moved to
  ``hippynn.custom_kernels.polynomials.polynomials_pytorch``. ``calc_invariants`` can
  still be imported from ``hippynn.layers.hiplayers.tensors``.
- ``USE_CUSTOM_KERNELS="sparse"`` and ``set_custom_kernels("sparse")`` are no longer
  accepted. Use ``USE_ENV_KERNELS="sparse"`` instead. ``CUSTOM_KERNELS_AVAILABLE``
  now lists packages. ``set_custom_kernels()`` and ``CUSTOM_KERNELS_ACTIVE`` now report
  the selected package rather than an individual kernel implementation. For the available
  implementations of the environment sums, use ``MessagePassingKernels.get_available_implementations()``.
- The pytorch environment sums are now registered as ``"pytorch_compile"`` and ``"pytorch_raw"``.
  With ``USE_ENV_KERNELS="pytorch"`` we try them in that order. Set ``USE_ENV_KERNELS="pytorch_raw"``
  to use the sums without ``torch.compile``.
- For authors of custom kernels, ``MessagePassingKernels`` no longer takes a ``compiler``
  argument, and ``wrap_envops`` takes the implementation name as its first argument.
  ``get_id_and_starts``, ``resort_pairs`` and ``resort_pairs_cached`` now require the
  number of atoms (``output_size``) and include atoms with no neighbors in the result.
- ``active_directory`` no longer changes the working directory, unless ``chdir=True`` is passed.
  Instead, it sets the directory where hippynn writes and reads its own files (checkpoints, logs, plots).
  Relative dataset paths are therefore no longer affected by ``active_directory`` (#202).
- For authors of custom nodes, the parent expansion now runs before the module is built:

  - Put ``ExpandParents`` before ``AutoModule`` in the bases.
  - Pass settings of the module to ``super().__init__``, as ``module_kwargs`` or through ``auto_module_kwargs``.
    Values that a node puts in ``self.module_kwargs`` are now ignored.
  - To find settings in the parents, use ``@parent_expander.modify_kwargs_with_match(...)``, or ``@parent_expander.modify_kwargs``
    for any parents. List settings of the module in ``auto_module_kwargs``.
  - Methods for the parent expansion get all keyword arguments of the node, so they need ``**kwargs``.
  - ``self.expand_parents`` returns the parents and the keyword arguments, not only the parents. Nodes don't need to call it
    anymore, since ``ExpandParents.__init__`` does.
  - ``parent_expansion_kwargs`` is a tuple of names, and can't be a dictionary that renames them. The ``expansion_kwargs``
    argument of nodes is removed. Pass these keyword arguments to the node directly.

- Networks take ``possible_species`` and ``dist_hard_max`` for finding their parents only from ``module_kwargs``, even if they are
  given their own ``module``.
- If a setting of an ``AutoModule`` node is given both directly and in ``module_kwargs``, the value in ``module_kwargs`` is used.
- ``precompute_pairs`` no longer has the ``make_dense`` argument. It left out all pairs within one cell, so energies and forces
  were wrong. The sparse cache now works with ``num_workers`` above zero, so you can leave the argument out.
- ``log_terminal`` only logs output from the current context, not from other threads.
- ``load_model_from_cwd`` and ``load_checkpoint_from_cwd`` are renamed to ``load_model_from_active_directory``
  and ``load_checkpoint_from_active_directory``. The old names still work with a deprecation warning.
- ``MLIAPInterface`` now applies ``distance_unit`` as documented, as the model's distance unit in
  LAMMPS units, and to the cutoff as well. Results with a ``distance_unit`` other than 1 change;
  rebuild saved interfaces that set a ``distance_unit``.
- Newly built ``VecMag`` nodes and modules keep the magnitude dimension (``keepdim=True``), giving e.g. shape
  ``(n_systems, 1)`` like other system-level quantities. Pass ``keepdim=False`` for the old 1-d output.
  Pickled modules, state dicts, and ``savegraph`` records saved before this change keep the old behavior.
- ``VecMag`` takes the magnitude over the last dimension rather than dimension 1. This is the same for
  ``(n, 3)`` inputs, and also handles e.g. padded forces ``(n_systems, n_atoms, 3)`` and multi-target dipoles.
- ``AtomizationEnergy`` no longer decays its initial weights when constructed, and no longer accepts a
  ``decay_factor`` argument. Call ``hierarchical_energy_initialization`` on it instead, which applies the decay
  without an E0 fit (no database is needed).
- ``HChargeNode`` computes all the hierarchicality forms of ``HEnergyNode``: it gains the ``hierarchicality``
  (system), ``mol_hier`` and ``batch_hier`` outputs, and ``HCharge`` now takes the system index and number
  of systems as inputs. Models with ``HChargeNode`` saved before this change can still be loaded,
  without the new outputs.
  The atom-level ``charge_hierarchality`` output is renamed ``atom_hier``; the old name still works with a
  deprecation warning. Single-level charge models now give zero hierarchicality instead of ``None``.
- The ``pair_coord`` output of ``OpenPairIndexer`` and ``ExternalNeighborIndexer`` now points from the second atom to the first,
  like in the other pair finders.
- ``MLIAPInterface`` works on a copy of the model by default (``copy_model=True``), so it no longer
  moves, casts, or adds LAMMPS communication hooks to the model it is given, and later changes
  to that model do not reach the interface. Pass ``copy_model=False`` to use the model's own modules.
- The conversions for the ``units`` ``"Hartree"`` and ``"Bohr"`` in ``ChEQNode`` were wrong and are corrected, so new models
  with these units give different results. Models saved before this change still give the energies they were trained with.
- The ``out_U`` and ``out_chi`` outputs of ``ChEQNode`` are in the energy unit of the model, instead of always in eV.
- Removed the ``lower_bound`` argument of ``ChEQNode``, which had no effect.
- ``MultiGradientNode`` takes its parents as one tuple, like ``GradientNode``: ``MultiGradientNode(name, (energy, *coordinates), signs)``.
- The ``n_dist`` argument of ``HBondSymmetric``, and so of the ``module_kwargs`` of ``HBondNode``, is renamed to ``n_sensitivities``
  to match the networks. Saved models still load.
- ``first_is_interacting`` of ``HEnergyNode`` and ``module`` of ``HChargeNode`` are now keyword arguments only.
- The padded form of pairs, such as bonds from ``Predictor``, now has the value of the nearest periodic image. Before, it was the
  value of any image, which could change from run to run. To get all images, use ``keep_index_states`` of ``Predictor``.
  ``PairDeIndexer`` needs the pair distances for this, so saved graphs which contain a ``PairDeIndexer`` no longer run.
- ``Predictor.apply_to_database`` takes its batches from ``make_generator`` for all databases, so the database needs to have all arrays
  of its ``inputs`` and ``targets``, with the inputs of the model among them. It no longer takes ``single_prediction``.

New Features:
-------------

- ``Predictor`` has a new option ``keep_index_states`` to return the values of atoms and pairs without padding, for all outputs
  or for a list of them. For periodic systems, this gives the values of all images of a pair, where the padded form only has room for one.
- ``Predictor.db_split_iterator`` gives the predictions for a split of a database one batch at a time, so that you can save
  predictions which don't fit in memory together.
- ``savegraph`` and ``loadgraph`` support loss graphs.
- The physical constants in ``ChEQ`` are arguments, in the units of the model. The ``units`` argument gives the default
  values in those units, and also takes sizes in ``ase.units``.
- ``active_directory`` can be used as a path, e.g. ``active_directory / "file.pt"``.
- ``setup_and_train``, ``load_checkpoint``, and ``load_saved_tensors`` take a ``directory`` argument.
- ``ContextDirectory`` in ``hippynn.tools`` provides context-local directories like ``active_directory``.
- ``open_if_needed`` and ``infer_filetype`` accept ``os.PathLike`` filenames.

- Added ``hippynn.databases.utils`` with tools to load databases from multiple
  formats (``load_database``: npz, npy, h5, ASE, and SNAP files), auto-detect relevant keys (``auto_detect_key``:
  species, coordinates, cell, etc.), and write databases to ``.extxyz``
  (``write_extxyz``).
- Added ``hippynn.databases.metadatabase`` to generate and inspect metadata
  (e.g. species combinations) from npz/h5 databases, with new examples.
- Auto-key-detection is now used throughout: ``PyAniFileDB``/``PyAniDirectoryDB``,
  ``Database`` outlier-trimming, and ``calculate_min_dists`` no longer require
  hardcoded/explicit key names.
- Added new linear-scaling neighbor list capability, allowing training
  to very large systems.
- Added new network type, HIP-HOP-NN.
- Added capability to use LAMMPS-MLIAP comm features to remove the need
  for extensive halo regions when using multiple interaction layers.
- Addition of a variety of tools to the ``molecular_dynamics`` subpackage 
  including ones for: applying coarse-graining mappings, calculating
  RDFs and ADFs, reading LAMMPS and Gromacs data into a format usable
  for training ``hippynn`` models, and writing trajectories to .extxyz files
  for visualization.
- Enhanced coarse-graining example by adding: example pipeline for processing
  AA data to use in training CG model, capability to use a species-pair-specific 
  repulsive potential, extended processing of data from CG MD, and a notebook 
  for visualizing the repulsive potentials. 
- Added a coarse-graining example for mixtures.
- Additional examples for pytorch lightning and simple inference
- Efficient Hessian training using matrix probing techniques.
- New profiling tool for easily capturing the CPU/GPU efficiency of your experiment.
- Additional example for multi-fidelity training
- Additional example for knowledge distillation
- Added classical charge equilibration methods and associated examples
- Added graph serialization: ``savegraph`` and ``loadgraph`` save and restore a
  full ``GraphModule`` in pkl, pt, json, or yml format, and warn when the saved
  protocol version does not match the current one.
- Added the ``SerializableNode`` mixin, which lets node classes declare the
  attributes stored in their serialized records. ``InputNode`` and ``AutoModule``
  use it.
- Added triton kernels for HIP-NN-TS and HIP-HOP-NN: a fused tensor message passing
  kernel (``custom_kernels.tensor_envsum``) and polynomial evaluation of the HIP-HOP-NN
  invariants (``custom_kernels.hop_invariants``), which also has a numba implementation for CPU.
  ``USE_POLYNOMIAL_KERNELS="triton_parallel"`` evaluates each polynomial in a separate triton program.
- Registered the accelerated environment sums, tensor products, indexed bilinear products
  and polynomial evaluations as pytorch custom operators for use with ``torch.compile``.
- Added ``custom_kernels.indexmul``. With automatic selection we try triton, numba,
  sparse pytorch and dense pytorch in that order.
  Set ``USE_ENV_KERNELS="indexmul"`` to use it for ``envsum``, ``sensesum`` and ``featsum``.
- ``custom_kernels.tensor_envsum`` now prefers ``"triton_indexmul"`` when available.
  Set ``USE_TENSOR_ENV_KERNELS`` to ``"envsum"`` for the ordinary environment sum
  or ``"triton"`` for the fused tensor kernel.
- Added a Metal implementation of ``custom_kernels.indexmul`` for Apple GPUs (``"mps"``),
  using ``torch.mps.compile_shader``. With automatic selection we prefer it to numba,
  and ``envsum``, ``sensesum``, ``featsum`` and ``tensor_envsum`` use it through ``"mps_indexmul"``.
  Previously automatic selection on Apple GPUs chose numba for the environment sums, which
  failed for tensors on the GPU. It supports
  single and half precision and bfloat16, and uses numba on the CPU if it is available.
- Added a Metal implementation of ``custom_kernels.hop_invariants`` for Apple GPUs (``"mps"``),
  which generates the same code as ``"triton_codegen"`` in the Metal shading language.
  With automatic selection we prefer it to numba. It supports the same floating point types
  as the Metal indexmul.
- In HIP-NN, HIP-NN-TS and HIP-HOP-NN we can now multiply the features by the interaction
  weights before summing over neighbors (``INTERACTION_SCHEDULE="premix"``) or afterwards
  (``"postmix"``). Use ``"heuristic"`` or ``"auto"`` (the default) to choose the order for each layer.
  Inside ``torch.compile``, these two compare the cost for each pair rather than timing both orders.
  HIP-NN-TS models saved before ``cusp_reg`` was a parameter can have forces that are sensitive to
  roundoff for symmetric structures. Use ``"postmix"`` to reproduce earlier results for them.
- Added ``TRITON_AUTOTUNE`` to control how many configurations to try for the triton
  interaction kernels (``"off"``, ``"fast"``, ``"moderate"`` or ``"full"``). The default is ``"fast"``.
- Use ``custom_kernels.clear_caches()`` to clear the cached pair orderings, interaction
  schedules, polynomial tables and evaluators, and triton tuning choices.
- Added higher-order contractions to the HIP-HOP-NN polynomial kernels.
  ``USE_POLYNOMIAL_KERNELS="triton_codegen"`` generates triton code for the invariants
  and their derivatives using Gluon. This is now the default on NVIDIA GPUs when Gluon is available.
- ``USE_CUSTOM_KERNELS="auto"`` now selects an implementation independently for each
  family of kernels. For the ordinary environment sums we now prefer cupy to numba
  when triton is unavailable. The ``USE_ENV_KERNELS``, ``USE_TENSOR_ENV_KERNELS``, ``USE_INDEXMUL_KERNELS``
  and ``USE_POLYNOMIAL_KERNELS`` settings override this choice for the individual families.
- Added a QM9 example, ``QM9_example.py``, which trains to any combination of energies, forces,
  Mulliken charges, and dipole magnitudes. ``process_QM9_data.py`` prepares the dataset and no
  longer needs pandas or rdkit.
- ``AtomizationEnergyNode`` now has the ``atom_energies``, ``atom_hier``, ``mol_hier`` and ``batch_hier``
  outputs of ``HEnergyNode``. Its existing outputs keep their positions.
- ``AtomizationEnergy`` takes ``n_target`` for multiple targets, like ``HEnergy``; pass it through
  ``module_kwargs`` on ``AtomizationEnergyNode``. ``create_henergy_equivalent`` keeps the number of targets.
- ``VecMag`` takes a ``keepdim`` keyword, which can be passed to the node.
- Added ``AtomizationChargeNode`` (module ``AtomizationCharge``), which predicts charges that are exactly zero
  for isolated atoms, in the same way as ``AtomizationEnergyNode``. It has the same outputs as ``HChargeNode``.
- Added ``hierarchical_charge_initialization``, the charge counterpart of ``hierarchical_energy_initialization``.
  It sets the non-interacting charge of each species to its mean in the training data, and decays the
  interacting layers by ``df**N``. Without a database, or for ``AtomizationCharge``, only the decay is applied.
- ``QM9_example.py`` regularizes the charges with their batch hierarchicality (``--charge_hier_weight``) when
  training to charges or dipoles, initializes them with ``hierarchical_charge_initialization``, and uses
  ``AtomizationChargeNode`` with ``--atomization_consistent``.



Improvements:
-------------

- The README in ``examples`` lists all of the example scripts by topic (#113).
- ``Predictor.apply_to_database`` works with databases which do not hold their arrays in memory,
  by taking batches from ``make_generator`` (#192).
- Checkpoints of ``HippynnLightningModule`` can be loaded without an additional structure file (#207).
  They contain the graphs in the form that ``savegraph`` uses, and load with ``weights_only=True``.
- Adjust the Database loader so that data is immediately transformed into
  PyTorch Tensors, rather than performing this transformation as part of 
  creating the data splits. 
- New variant of ``AseDatabase`` named ``AseDatabaseIterable``. Accepts an 
  iterable of ``ase.Atoms`` objects (e.g., the result of ``ase.io.read`` 
  or ``ase.io.iread``).
- Improve speed of `calculate_rdf` and `calculate_adf` functions.
- HIP-NN and HIP-HOP-NN are faster on the CPU. The numba implementation of ``sensesum`` is now vectorized, and
  the tails of the sensitivity functions are zero below 1e-18, since single precision denormal numbers are slow.
- If a custom kernel fails to import after its package has been imported, we warn
  about that kernel and continue trying the other implementations.
- ``environment.yml`` replaces ``conda_requirements.txt``, creating a conda environment with all dependencies
  from conda-forge. ``requirements.txt`` is removed, as ``pyproject.toml`` lists the dependencies.
  ``MDAnalysis`` is added to the ``full`` optional dependencies.
- Added ``hippynn.custom_kernels.indexed_bilinear.test_speed_indexmul`` to compare the speed of the
  indexmul implementations for each indexmul operation and the derivatives of ``mixmsg`` and ``angsum``,
  which use the new ``angdot``. The speed test configurations in ``test_env`` now specify
  the number of tensor components, ``n_alpha``, separately from the number of sensitivities.
- ``ani1x_training.py`` can run on MPS devices, adds L2 regularization (``--l2_weight``, default ``1e-6``),
  and now defaults to ``--tensor_order 3`` (HIP-HOP-NN) and ``--init_lr 1e-4``.
- ``HBondNode`` takes the number of sensitivity functions and the distances from a HIP-NN network, if they are not given
  in ``module_kwargs``. For other networks, they have to be given.
- Training now stops with an error if the training loss is NaN or infinite, before the optimizer uses its
  gradient. The error names the epoch, the batch, and where in the loss the value first appears.

- The outputs of ``PairFilter`` have the same names as those of the pair finders, such as ``pair_dist``.
  The old names, such as ``out_pair_dist``, are deprecated.
- There is only one ``IndexNode`` for each output of a node. Making another one returns the existing node.
- ``savegraph`` raises an error for nodes which were given their own module.

Bug Fixes:
----------
- Fix ``PairCacher`` ignoring the number of images of its pair finder.
- ``Predictor`` now returns scalar outputs. They were left out without a message. With ``batch_size``, there is one value per batch.
- The result of an operation with a number on the left, such as ``-1 * node``, now has the index state of the node. It was
  ``Scalar``, so ``Predictor`` left out these outputs, and ``HessianNode`` failed for a ``GradientNode`` with ``sign=1``.
- Fix the unwrapped positions of ``ASELangevinDynamics`` leaving out a part of the random displacement.
- Fix ``HippynnLightningModule.load_from_checkpoint`` failing because the structure file was never saved.
- Fix ``RaiseBatchSizeOnPlateau`` with ``HippynnLightningModule``. The batches kept their size, while the learning rate was
  lowered as if they had grown.
- ``RaiseBatchSizeOnPlateau`` only warns about ``verbose`` if it is given.
- Fix ``l1reg``, ``l2reg`` and ``lpreg`` failing in ``savegraph``.
- Fix ``l1reg`` computing L2 regularization. The order was not passed to the regularization module.
- Load saved models with ``HChargeNode``, ``CombineScreenings``, or ``LocalDampingCosine`` from older versions.
  The tests in ``tests/test_backwards_compatibility.py`` make models with older versions, and compare their outputs.
- Errors while building a graph now say which node was being built, its parents, and the step of the parent expansion.
  A ``NodeNotFound`` error also names the type of node that is missing.
- Fix ``HChargeNode`` and other targets changing the ``module_kwargs`` of the user, so that a second node
  with the same dictionary had the feature sizes of the first network.
- Fix ``CoulombEnergyNode`` and ``ScreenedCoulombEnergyNode`` failing to build a pair finder when the graph has none.
- Fix ``FuzzyHistogrammer`` joining the histograms of different atoms or systems into one axis. The output now has
  the shape ``(n_atoms, length)`` for atom values, and the index state of the input.
- Fix ``MolPairSummer`` failing for a batch with a single pair, unless the pair has a single feature.
- Fix creating ``RDFBins`` nodes, which failed since ``species_set`` was missing.
- Fix ``MinDistNode`` for positions which require gradients, and the shape of the locations when a batch has no pairs.
- Fix ``loadgraph`` for graphs with ``PairFilter``, ``MultiGradientNode``, the ``feature_nodes`` of a network,
  or ensembles from ``make_ensemble``.
- Fix the ``periodic`` argument of networks for a class of pair finder, such as ``PeriodicPairIndexer``, or a pair finder node.
- Fix looking up outputs of ``Predictor`` by the requested node, for nodes such as ``atom_energies`` that are converted
  to the padded form. With ``single_prediction=True``, the batch axis is now removed from the outputs, as documented.
- Fix ``WolfScreening`` failing when ``alpha`` is a number.
- Fix ``ASELangevinDynamics`` overwriting the velocities of frames which were already recorded, when running on a CPU.
- Fix ``WeightedMSELoss`` and ``WeightedMAELoss`` giving NaN for batches in which all weights are zero.
- Fix ``import hippynn`` failing when ``lammps.mliap`` cannot load the Python library.
- Fix ``MLIAPInterface`` in kokkos mode losing atom energies when the model and LAMMPS data
  are on different devices, and failing to pickle after an error.
- Fix ``MLIAPInterface`` forces disagreeing with the energy when ``distance_unit`` is set.
  Invalid values of ``distance_unit`` are now errors.
- Fix ``MLIAPInterface`` not moving its model to ``model_device`` when built directly, and
  saving it moving the model to the CPU.
- Fix ``MLIAPInterface`` on MPI ranks without local atoms reporting the previous step's
  energy and, in kokkos mode, hanging multilayer models.
- Fix ``MLIAPInterface`` failing to pickle after LAMMPS has loaded it.
- Fix ``MLIAPInterface`` forces of multilayer models with ``pair_style mliap unified ... 1`` (``ghostneigh``).
  LAMMPS drops the forces of pairs whose first atom is a ghost, and the interface now adds them itself.
  The per-atom virial still leaves these pairs out.
- ``HBondNode`` gave NaN for the hierarchicality of pairs beyond its cutoff.
- The stress had the wrong sign for cells with left-handed cell vectors.
- ``hierarchical_energy_initialization`` and ``AtomizationEnergy`` decayed level N by ``df**(2**(N-1))``
  (``1e-2, 1e-4, 1e-8, ...``) rather than the documented ``df**N``. Both now use ``df**N``; only models
  with three or more interaction layers are affected.
- ``hierarchical_energy_initialization`` applied to ``AtomizationEnergy`` decayed its layers a second time,
  offset by one level. It now skips the E0 fit and decays every level once.
- ``HEnergy`` with a single hierarchical level returned ``batch_hier`` with shape ``(1,)``; it is now
  0-dimensional, like the multi-level case.
- ``ani1x_training.py --atomization_consistent False`` enabled atomization-consistent training;
  the flag is now ``--atomization_consistent`` / ``--no-atomization_consistent``.
- ``VecMag`` applied to a multi-target dipole ``(n_systems, n_targets, 3)`` took the norm over targets instead
  of the xyz components.
- ``LocalChargeEnergy`` used its linear layers for the quadratic term; it now uses ``layers_quad``.
- ``loadgraph`` did not restore the units of a ``ChEQNode``, so a model in kcal/mol gave energies in eV.
- Second derivatives of ``ChEQ`` with respect to positions were nan.
- ``ChEQNode`` has ``charge`` as its main output, instead of the text ``"charge"``.
- ``ChEQNode`` warned about periodic boundaries when none were present, and not when they were.
- ``LocalEnergyNode`` did not build its module, so no model could be made with it. The example
  ``singlet_triplet_model.py``, which uses it, runs again, and reads the published dataset (#111).
- The PYSEQM interface works with current PYSEQM, where ``Energy`` and ``hcore`` take a ``Molecule`` and
  ``sym_eig_trunc1`` was renamed (#223). With that PYSEQM installed, ``import hippynn`` failed.
  A PYSEQM which cannot be used now gives a warning when importing hippynn.
  Older versions of PYSEQM are no longer supported. The examples in ``examples/pyseqm`` run again.
- Fixed dtype bug in ``OneHotSpecies`` species indexing.
- Fixed ``Database`` split-mask comparison (tensor cast, ``.any()`` instead of
  ``.all()``) and a ``torch.sum`` reduction bug when trimming outliers on
  scalar per-system properties.
- Fix issue with friction coefficient being calculated incorrectly in
  LangevinDynamics.
- ``ASELangevinDynamics`` with ``fix_cm=True`` stopped with an error for several systems, or mixed up their
  centers of mass if there were as many systems as atoms.
- Fix issue with optional dependencies being required by molecular dynamics subpackage
- Fix bug in Predictor.add_output
- Fix ``calculate_rdf`` normalization. RDFs were normalized by the number of pairs
  inside the cutoff sphere rather than by N_j N_k / V. Species-pair RDFs
  between different species also double counted pairs.
- Fix a single ``(3, 3)`` cell being tiled to the wrong shape in ``calculate_rdf``
  and ``calculate_adf``.
- Fix ``extract_trajectory_data`` modifying a shared default ``mda_universe_kwargs``
  between calls, raising an error for files without velocities or forces, and
  silently ignoring non-orthorhombic cell angles (now a ``ValueError``).
- Fix ``HippynnCalculator`` with a ``dist_unit`` other than angstroms using the wrong
  neighbor-list cutoff and periodic cell. Invalid values of ``dist_unit`` are rejected.
- Fix pair-list reuse check in ``PairMemory`` to use per-atom displacement.
- Fix the open and periodic pair indexers silently missing pairs, and ``HVPVector`` selecting blank atoms,
  when blank atoms were not after all the real atoms of a system.
- Fix loading of models with old  ``ValueNode`` location with deprecation.
- Fix ``precompute_pairs``, which raised errors for all pair finders. It now also works with ``SparsePairIndexer``,
  the default for periodic systems, and raises an error if ``n_images`` is too small.
- Fix ``hippynn.optimizer.Optimizer`` moving atoms uphill in energy when ``force_sign`` was not given, and failing
  when ``force_key`` was not given or was a node.
- Fix ``Predictor`` for atom values without a feature axis, such as ``MinDistNode.min_dist_atom``.
- Fix ``PairFilter`` for the pairs of ``SparsePairIndexer``.
- Fix ``RaiseBatchSizeOnPlateau`` failing with ``threshold_mode="abs"``.
- Correct the default of ``batches_per_epoch`` in the documentation of ``setup_and_profile``.


0.1.0
=======

Breaking changes:
-----------------

- ``set_e0_values`` has been renamed to ``hierarchical_energy_initialization``.
  The old name is still provided but deprecated, and will be removed.
- The argument ``restore_db`` has been renamed to ``restart_db``. The affected
  functions are ``load_checkpoint``, ``load_checkpoint_from_cwd``, and
  ``restore_checkpoint``.
- ``database.make_trainvalidtest_split`` now only takes keyword arguments to
  avoid confusion. Use ``make_trainvalidtest_split(test_size=a, valid_size=b)``
  instead of ``make_trainvalidtest_split(a, b)``.
- Invalid custom kernel specifications are now errors rather than warnings.
- Method of specifying units for custom MD algorithms has changed.

New Features:
-------------

- Added a new custom cuda kernel implementation using triton.
  These are highly performant and now the default implementation.
- Exporting any database to NPZ or H5 format after preprocessing can be done with a method call.
- Database states can be cached to disk to simplify the restarting of training.
- Added batch geometry optimizer features in order to optimize geometries
  in parallel on the GPU. Algorithms include FIRE, Newton-Raphson, and BFGS.
- Added experiment pytorch lightning trainer to provide for simple parallelized training.
- Added a molecular dynamics engine which includes the ability to batch over systems.
- Added examples pertaining to coarse graining.
- Added pair finders based on scipy KDTree for training to large systems.
- Added tool to drastically simplify creating ensemble models. The ensemblized graphs
  are compatible with molecular dynamics codes such ASE and LAMMPS.
- Added the ability to weight different systems/atoms/bonds in a loss function.
- Added new function to reload library settings.
- Added atomization-consistent node which exactly constrains their predictions in a dissociated limit.
- Added node to split by species. Can be used to calculate or plot loss by species.
- New ASELangevinDynamics updater for MD module. Implements the algorithm used by ASE. Different from 
  older LangevinDynamics updater. Expected to be more numerically stable. 
- Added batch size to MolecularDynamics class. This is passed to the model during each step.
- New function ``swap_pairfinder`` to easily find and replace an existing PairIndexer node with a new one, 
  potentially adjusting its parent nodes if needed. Example of usage in ``molecular_dynamics.py`` example.


Improvements:
-------------

- Eliminated dependency on pyanitools for loading ANI-style H5 datasets.
- SNAPjson format can now support an optional number of comment lines.
- Added unit conversion options to the LAMMPS interface.
- Improved performance of bond order regression.
- It is now possible to limit the memory usage of the MLIAP interface in LAMMPS
  using a library setting.
- Provide tunable regularization of HIP-NN-TS with an epsilon parameter, and
  set the default to use a better value for epsilon.
- Improved detection of valid custom kernel implementation.
- Improved computational efficiency of HIP-NN-TS network.
- ``StressForceNode`` now also works with batch size greater than 1.
- Allow testing of splits of arbitrary names using test_model, as long as those splits contain the required variables.
- Add example of how to use LAMMPS with a hippynn coarse-grained force field to the ``coarse-graining`` example.


Bug Fixes:
----------

- Fixed bug where custom kernels were not launching properly on non-default GPUs
- Fixed error when LAMMPS interface is in kokkos mode and the kokkos device was set to CPU.
- MLIAPInterface objects
- Fixed bug with RDF computer automatic initialization.
- KDTreeNeighbors finds at most one pair for each set of points. If pair cutoff is more than half
  the length of one of the cell sides, it will fail to identify all of the pairs. Added error if
  this occurs.
- Starting in PyTorch 2.6, the default value of ``weights_only`` has been changed to ``True``. To maintain compatibility
  with this release, the ``hippynn`` object ``MetricTracker`` is added the list of objects which PyTorch can load with 
  ``weights_only=True``. Functions which are intended to load structure files have been updated to explicitly use 
  ``weights_only=False`` by default. In such cases, the argument ``weights_only`` has been exposed to the user and a 
  warning message has been added to the function documentation. 
  

0.0.3
=======

Breaking changes:
-----------------

- The minimum python version has been increased to 3.9

New Features:
-------------

- Add nodes for non-adiabatic coupling vectors (NACR) and phase-less loss.
  See /examples/excited_states_azomethane.py.

- New MultiGradient node for computing more than one partial derivative
  using a single call to automatic differentiation.

Improvements:
-------------

- Multi-target dipole node now has a shape of (n_molecules, n_targets, 3).

- Add out-of-range warning to FuzzyHistogrammer.

- Create Memory parent class to remove redundancy.

- New setting TIMEPLOT_AUTOSCALING. If True (default), time plots with 
  log-scaling on the axes will only be produced if warranted by the data.
  If False, time plots with linear-scaling and log-scaling will be produced
  every time.

Bug Fixes:
----------

- Fix KDTreePairs issue caused by floating point precision limitations.

- Fix KDTreePairs issue with not moving tensors off GPU.

- Enable PairMemory nodes to handle batch size > 1.


0.0.2a2
=======

New Features:
-------------

- New FuzzyHistogrammer node for transforming scalar feature into a fuzzy/soft 
  histogram array

- New PeriodicPairIndexerMemory node which removes the need to recompute 
  pairs for each model evaluation in some instances, leading to speed improvements

- New KDTreePairs and KDTreePairsMemory nodes for computing pairs using linearly-
  scaling KD Tree algorithm. 

Improvements:
-------------

- ASE database loader added to read any ASE file or list of ASE files.

Bug Fixes:
----------
- Function 'gemerate_database_info' renamed to 'generate_database_info.'

- Fixed issue with class Predictor arising when multiple names for the same output node are provided.

- Fixed issue with MolPairSummer when the batch size and the feature size are both one.

0.0.2a1
=======

Improvements
------------

- Filtering scheme for pairfinders to avoid processing of unneeded data.


0.0.1
=====

Improvements:
-------------

- new "glue-on" method for damping coulomb energies locally

- Improve compatibility with ASE functions such as mixing calculators
  and trajectory saving.

0.0.1b4
=======

New Features:
-------------

- Added an interface to LAMMPS using the LAMMPS MLIAP UNIFIED pair style.
  see /examples/lammps/ and the documentation for more information.

Improvements:
-------------

- Add a setting to create plots with transparent backgrounds

- Improvements to documentation display

- Add an example for training to the Ani-1x dataset directly from
  the h5 file.

- ASE Calculator is now compatible with more ASE functions including
  mixing with other calculators.

- Cross-device restarting is now properly handled. Corresponding documentation
  has been added.

Bug Fixes:
----------

- Fixed a bug which expected files saved in a .pkl format,
  when in fact they are saved as .pt (pytorch) files.

- Fixed a bug in parsing of local settings file.

- Fixed a bug in parsing of settings through environmental variables.

- Fixed a false low distance warning when sensitivity functions are plotted.


0.0.1b3
=======

New Features:
-------------

- Cupy based interaction kernels are now available (GPU only). These
  kernels are typically higher performance than numba-based kernels,
  although overall gains will depend on many factors.
  To activate the kernels, install cupy.

Improvements:
-------------

- Sorted values of pair-lists handled by custom kernels are now cached.
  This drastically improves the ease of saturating the GPU by reducing
  the need for pair synchronization

- Numba GPU kernel overhead has been reduced by speeding up the time
  to convert between the torch and numba GPU array types.

- Misc. other improvements to reduce CPU/GPU synchronization needs.

- PyAnitools database is now more flexible and can read additional properties,
  for example parsing the COMP6 test set.


Bug Fixes:
----------

- small bugs in database loading


0.0.1b1
=======

New features:
-------------

- PeriodicPairIndexer can now handle arbitrary cells sizes with
  arbitrary boundary conditions, and is suitable for use in
  general training sets. As a result, it is no longer necessary to use
  DynamicPeriodicPairs, and caching pairs is less likely
  to bring performance improvements.

Improvements
------------

- The throughput of DynamicPeriodicPairs has been dramatically increased.

- If numba fails to find a GPU, a better error message is displayed.

- Loss broadcasting debugging can be changed with a new setting variable.

Bug fixes:
----------

- Fixed a bug where _DispatchNeighbors module incorrectly indexed atoms
  in the case where blank atoms did not appear after real ones.

- Fixed a bug where an ASE calculator couldn't be created when the
  training PairFinder is a subclass of _DispatchNeighbors

- Fixed a bug where an ASE calculator couldn't be created when the
  encoder and species indexer were generated using a python list
  for species.

- Fixed a bug with the ASE calculator failing in open boundary conditions.

- Fixed an incompatibility between our API and the pytorch API that
  prevented loading pytorch schedulers from a checkpoint.

0.0.1a2
=======

New features:
-------------

- New Pair test format, ``PaddedNeighborNode``:
    - This node can convert pair-style lists into a flat array of neighbors for
      each atom in the batch.
    - The output indices will be padded with index values of [-1] so that the array
      is rectangular, and the output difference vectors padded with vectors of 0.

- New function ``calculate_min_dists``, node ``MinDistNode``
    - This node can compute the minimum distance from atoms to other atoms,
      and aggregate this information over systems.
    - The primary utility is encapsulated in ``hippynn.pretraining.calculate_min_dists``.
      This function computers the minimum distance between any pair of atoms for each
      molecule in the dataset. This information can be useful for identifying
      data which is physically problematic or for setting the initial parameters for
      distance sensitivity in a network.

Improvements:
-------------

- Pyanitools database improvements
    - Can now specify the key value to use as the species array.
    - Species array can be either string valued, i.e. ``['C','H','H','H']``,
      or integer valued, i.e. ``[6,1,1,1]``. Previously only strings were accepted.

Bug fixes:
----------

- DynamicPeriodicPairs would find pairs in the wrong images in some cases, fixed.

- Scalar broadcasting of a node with a scalar, e.g. in algebraic operations, was broken, this is fixed.

- ``allow_unfound`` argument for databases was not working for some database formats.

- Anitools Databases were not filtering arrays, this is fixed.

0.0.1a
======
Initial public release.

