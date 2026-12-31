Periodic Boundary Conditions
============================


If your systems are periodic, give the network a cell node and set ``periodic=True``.


Example::

    species = inputs.SpeciesNode(db_name="species")
    positions = inputs.PositionsNode(db_name="coordinates")
    cell = inputs.CellNode(db_name="cell")
    network = networks.Hipnn("HIPNN", (species, positions, cell),
                             periodic=True, module_kwargs=network_params)

This finds pairs with a :class:`~hippynn.graphs.nodes.pairs.SparsePairIndexer`, and that's almost always all you need. 

It works by sorting the atoms and their periodic images into voxels about as wide as the cutoff distance, and only comparing
atoms in voxels near each other. 

It's very flexible: it works for cells of any shape: triclinic cells are fully supported.
All sizes are fine, too, including cells smaller than the cutoff.
A batch can mix systems of very different sizes.
With the default pairfinder, your atoms don't need to be inside of the cell, as it takes care of the wrapping.

It's also fast. Finding the pairs usually takes less time than the network needs for energies and forces,
so another pair finder won't save you much except in very specific circumstances. The time and memory it needs grow in proportion to the number of atoms.
On a GPU, the time grows only a little until you have around 10,000 atoms in a batch.



Other Pair Finders
------------------
You'll rarely need this, but in a few cases another pair finder may be faster. To use one, pass its class as ``periodic``::

    from hippynn.graphs.nodes.pairs import KDTreePairs

    network = networks.Hipnn("HIPNN", (species, positions, cell),
                             periodic=KDTreePairs, module_kwargs=network_params)

All of them find the same pairs, so you can also train with one and predict with another.

- :class:`~hippynn.graphs.nodes.pairs.KDTreePairs` may be faster for large systems on a CPU. The cells must be orthorhombic, with
  all sides longer than twice the cutoff. It needs scipy, and always searches on the CPU.
- :class:`~hippynn.graphs.nodes.pairs.DynamicPeriodicPairs` searches the systems one at a time, and compares all atoms of a system
  with each other. This may be faster if you evaluate a single small system at a time, but it's slow for batches, and takes
  a lot of time and memory for large systems.
- :class:`~hippynn.graphs.nodes.pairs.PeriodicPairIndexer` was the default in older versions. It compares all atoms of all systems
  in one step. On a GPU, this may save up to about 10 milliseconds per batch for small batches of small systems, but it can take
  much more time and memory for larger ones.

If you're not sure, time them on your own data.

Reusing Pairs in Molecular Dynamics
-----------------------------------
In molecular dynamics, the atoms only move a little between two steps, so there's no need to search for pairs each time.
:class:`~hippynn.graphs.nodes.pairs.KDTreePairsMemory` and :class:`~hippynn.graphs.nodes.pairs.PeriodicPairIndexerMemory`
keep their pairs until an atom has moved by more than half of the ``skin``, or the cell changes.

Let's assume you have a trained model with an ``energy`` node. You can swap its pair finder before you build a predictor::

    from hippynn.graphs.gops import swap_pairfinders
    from hippynn.graphs.nodes.pairs import KDTreePairsMemory

    swap_pairfinders(energy, KDTreePairsMemory,
                     module_kwargs={"dist_hard_max": network_params["dist_hard_max"], "skin": 1.0})

The ``skin`` is a distance, in the units of your positions. With a larger one, hippynn searches less often, but computes more
distances at each step. For a complete script, see ``examples/molecular_dynamics.py``.

``KDTreePairsMemory`` also needs orthorhombic cells, with all sides longer than twice the sum of the cutoff and the skin.
For other cells, use ``PeriodicPairIndexerMemory``. Each of its searches needs as much memory as ``PeriodicPairIndexer``.

Both only reuse pairs if you evaluate one system at a time, so they don't help in training.

Caching Pre-computed Pairs
--------------------------

If finding pairs takes up much of your training time, hippynn can find them once and store them with the database.
With the default pair finder this is often not worth it, so check first.

Assemble your modules for training, then run :func:`~hippynn.experiment.assembly.precompute_pairs` on the model.
This stores the pairs of each split of the database, and replaces the pair finder with an input node that reads them.
After that, assemble the modules again, and set the database to use the new inputs.

Example::

    from hippynn.experiment.assembly import precompute_pairs

    training_modules, db_info = assemble_for_training(train_loss, validation_losses)
    precompute_pairs(training_modules.model, database, n_images=4)
    training_modules, db_info = assemble_for_training(train_loss, validation_losses)
    database.inputs = db_info["inputs"]

If ``n_images`` is too small for your cells and cutoff, you'll get an error that says so. This doesn't work with ``KDTreePairs``
or the pair finders that reuse pairs.

What's not yet supported
------------------------
We don't yet support systems where some directions are periodic and others are open, in training or in the ASE interface.

We also don't support datasets that mix open and periodic systems. To deal with this, you can put your open systems
in a box that is larger than the system by at least the cutoff, as a pre-processing step.
