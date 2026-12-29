Pairs and Index Types
=====================

Usually hippynn finds the pairs of atoms for you, and arranges the arrays inside a model. This page is for when
you want to change how it does that, or use the pairs yourself.

Pair finders
------------

A pair finder is a node which finds all pairs of atoms within a cutoff.
When you give positions to a network, it makes one for you, with its own ``dist_hard_max`` as the cutoff.

For a periodic system, add the cell to the parents of the network, and set ``periodic=True``::

    cell = inputs.CellNode(db_name="cell")
    network = networks.Hipnn("HIPNN", (species, positions, cell), periodic=True, module_kwargs=network_params)

The cell has shape ``(n_systems, 3, 3)`` with the basis vectors as rows, see :doc:`/user_guide/databases`.

The defaults are usually fine. If finding pairs is slow or takes too much memory, you can pick another one:

.. list-table::
   :widths: 35 65
   :header-rows: 1

   * - Node
     - Use
   * - :class:`~hippynn.graphs.nodes.pairs.OpenPairIndexer`
     - Open boundaries, and the default without a cell. Compares all pairs of atoms in each system.
   * - :class:`~hippynn.graphs.nodes.pairs.SparsePairIndexer`
     - Periodic, and the default with ``periodic=True``. Uses a cell list, so the cost is linear in the number of atoms.
   * - :class:`~hippynn.graphs.nodes.pairs.PeriodicPairIndexer`
     - Periodic. Compares all pairs of atoms with all images of the cell. Good for batches of small systems.
   * - :class:`~hippynn.graphs.nodes.pairs.DynamicPeriodicPairs`
     - Periodic. Takes one system at a time, which needs less memory and is slower.
   * - :class:`~hippynn.graphs.nodes.pairs.KDTreePairs`
     - Periodic, with scipy on the CPU. Needs an orthorhombic cell, and a cutoff below half of the shortest side.
   * - :class:`~hippynn.graphs.nodes.pairs.PeriodicPairIndexerMemory`,
       :class:`~hippynn.graphs.nodes.pairs.KDTreePairsMemory`
     - Reuse the pairs between steps of a simulation. These take a batch of one system.
   * - :class:`~hippynn.graphs.nodes.pairs.ExternalNeighborIndexer`
     - Takes pairs found by another code. The ASE interface uses this.

:doc:`/examples/periodic` shows how to use one of these when you build the model.

You can also exchange the pair finder of a trained model, for example to reuse the pairs in a simulation::

    from hippynn.graphs.gops import swap_pairfinders
    from hippynn.graphs.nodes.pairs import KDTreePairsMemory

    swap_pairfinders(energy, KDTreePairsMemory, module_kwargs={"dist_hard_max": 7.5, "skin": 1.0})

Here, ``energy`` can be any node connected to the pair finder, and ``dist_hard_max`` must be the cutoff
of your model. This changes the graph in place, so build your ``Predictor`` afterwards.
For a full script, see `molecular_dynamics.py`_.

.. _molecular_dynamics.py: https://github.com/lanl/hippynn/blob/development/examples/molecular_dynamics.py

Pairs with a shorter cutoff
---------------------------

If two parts of a model need different cutoffs, such as a network and an electrostatic energy, you only have to
search once. Use the longer cutoff, and select the closer pairs with
:class:`~hippynn.graphs.nodes.pairs.PairFilter`::

    from hippynn.graphs.nodes.indexers import acquire_encoding_padding
    from hippynn.graphs.nodes.pairs import PairFilter, PeriodicPairIndexer

    encoder, padding = acquire_encoding_padding(species, species_set=network_params["possible_species"])
    long_pairs = PeriodicPairIndexer("LongPairs", (positions, species, cell), dist_hard_max=6.0)
    short_pairs = PairFilter("ShortPairs", long_pairs, dist_hard_max=5.0)
    network = networks.HipnnVec(
        "network",
        (
            padding.indexed_features,
            short_pairs.out_pair_first,
            short_pairs.out_pair_second,
            short_pairs.out_pair_dist,
            short_pairs.out_pair_coord,
        ),
        module_kwargs=network_params,
    )

The outputs have the names of the original pair finder with ``out_`` in front. If you use ``Hipnn``, leave out
``out_pair_coord``. You can't filter a ``SparsePairIndexer`` this way, because it doesn't compute all of the outputs.

Dense neighbor lists
--------------------

A pair finder gives you flat lists, with one entry for each pair. ``pair_first`` and ``pair_second`` are the indices of
the two atoms, ``pair_dist`` is the distance, and ``pair_coord`` is the vector between them.
If you'd like one row of neighbors for each atom, use :class:`~hippynn.graphs.nodes.pairs.PaddedNeighborNode`::

    from hippynn.graphs import find_unique_relative
    from hippynn.graphs.nodes.pairs import PaddedNeighborNode
    from hippynn.graphs.nodes.tags import PairIndexer

    pairfinder = find_unique_relative(network, PairIndexer)
    neighbors = PaddedNeighborNode("neighbors", pairfinder)

This works if your network has one pair finder. If there are several, as in the previous example, pass one yourself,
such as ``long_pairs``. A ``PairFilter`` doesn't work here, because its outputs have different names.

``neighbors.j_list`` has shape ``(n_atoms, n_neighbors_max)`` with ``-1`` for blank entries, and
``neighbors.rij_list`` has shape ``(n_atoms, n_neighbors_max, 3)``.

Padding
-------

If your systems have different sizes, the database pads the smaller ones with blank atoms, which have species ``0``.
The network doesn't see these. A :class:`~hippynn.graphs.nodes.indexers.PaddingIndexer` first puts the real atoms
of all systems in one list, and its outputs ``system_index`` and ``atom_index`` tell you where each one came from.
So it doesn't matter which positions or forces you store for blank atoms.

Index types
-----------

Each node has an ``index_state``, which says how its tensor is arranged:

.. list-table::
   :widths: 20 50 30
   :header-rows: 1

   * - ``IdxType``
     - Shape
     - Example
   * - ``Scalar``
     - One value for the batch
     - Losses, ``batch_hier``
   * - ``Systems``
     - ``(n_systems, ...)``
     - Energy, cell
   * - ``SysAtom``
     - ``(n_systems, n_atoms_max, ...)``, padded
     - Species and positions
   * - ``Atoms``
     - ``(n_atoms, ...)``, without blank atoms
     - ``atom_energies``
   * - ``Pairs``
     - ``(n_pairs, ...)``
     - ``pair_dist``, bonds
   * - ``SysAtomAtom``
     - ``(n_systems, n_atoms_max, n_atoms_max, ...)``, padded
     - Bonds in the database
   * - ``QuadMol``, ``QuadPack``
     - ``(n_systems, 9)`` and ``(n_systems, 6)``
     - Quadrupoles
   * - ``Unlabeled``
     - Not known
     - Other inputs

You usually don't need to convert between these, because nodes do it for you.
In this example, the positions have padding and the energies don't::

    weighted_positions = positions * henergy.atom_energies
    print(weighted_positions.index_state)  # IdxType.Atoms

Algebra and losses use the forms without padding, so blank atoms don't count in your loss.
:class:`~hippynn.graphs.Predictor` gives you the padded forms, so that you can compare the results to your database.

If you do need to convert a node yourself, use :func:`~hippynn.graphs.indextypes.index_type_coercion`::

    from hippynn.graphs import IdxType
    from hippynn.graphs.indextypes import index_type_coercion

    positions_by_atom = index_type_coercion(positions, IdxType.Atoms)

If you're writing your own node, see :doc:`/user_guide/custom_nodes` for how to set its index type.
