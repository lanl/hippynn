Preparing Data
==============

Before you train to a dataset, you'll want to check the units and signs, subtract the energies of the atoms,
look for bad data, and split off some systems for testing. Let's go through these in order.
For the shapes of the arrays, see :doc:`/user_guide/databases`.

Choosing a database class
-------------------------

Pick the class that fits the files you have:

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - Class
     - Data
   * - :class:`~hippynn.databases.DirectoryDatabase`
     - One ``.npy`` file for each array
   * - :class:`~hippynn.databases.NPZDatabase`
     - One ``.npz`` file
   * - :class:`~hippynn.databases.PyAniFileDB`, :class:`~hippynn.databases.PyAniDirectoryDB`
     - HDF5 files in the pyanitools format
   * - :class:`~hippynn.databases.SNAPDirectoryDatabase`
     - FitSNAP JSON files
   * - :class:`~hippynn.databases.AseDatabase`
     - Any file that ``ase`` can read
   * - :class:`~hippynn.databases.Database`
     - Arrays in memory

If your systems have different sizes, the smaller ones need padding with zeros. For ``.npy`` and ``.npz`` files or arrays
in memory, you need to do this yourself. The other classes do it when they load the data.

Units and signs
---------------

hippynn doesn't convert units for you. The network parameters and the results are in the units of your data,
see :doc:`/user_guide/units`. A few things are easy to get wrong:

- Forces need the unit of the energy divided by the unit of the positions. If you convert the energy, convert
  the forces too.
- Some datasets have forces, and some have gradients. Use ``sign=-1`` in the ``GradientNode`` for forces, and
  ``sign=+1`` for gradients, see :doc:`/examples/forces`.
- Cells need the basis vectors as rows. If your model fits a periodic dataset poorly, try transposing the cells.

Atomic energies and precision
-----------------------------

Total energies from electronic structure codes are large, and most of that comes from the isolated atoms.
In ``float32``, an energy of 1000 Hartree can be off by about 0.02 kcal/mol just from storing it, and it gets worse
when you add and subtract. So we recommend loading the data in ``float64``, subtracting the energies of the atoms,
and only then converting to ``float32``.

hippynn loads ``float64`` arrays in the default type of pytorch, so let's change that while we open the file::

    import torch
    from hippynn.databases import NPZDatabase

    torch.set_default_dtype(torch.float64)
    database = NPZDatabase("total_energies.npz", inputs=None, targets=None, seed=0, allow_unfound=True)
    torch.set_default_dtype(torch.float32)

This loads every array in the file. Until you split the database, you can change them in ``database.arr_dict``.
Let's assume that your energies are in Hartree, and that you'd like to train in kcal/mol::

    from ase import units

    atom_energies = {1: -0.4993, 6: -37.8338, 7: -54.5733, 8: -75.0425}  # Hartree
    lookup = torch.zeros(max(atom_energies) + 1, dtype=torch.float64)
    for species, atom_energy in atom_energies.items():
        lookup[species] = atom_energy

    arrays = database.arr_dict
    energy = arrays["energy"]
    energy = energy - lookup[arrays["species"]].sum(dim=1).reshape(energy.shape)

    conversion = units.Ha / (units.kcal / units.mol)
    arrays["energy"] = energy * conversion
    arrays["forces"] = arrays["forces"] * conversion

    for name, array in arrays.items():
        if array.dtype == torch.float64:
            arrays[name] = array.float()

    database.inputs = ["species", "coordinates"]
    database.targets = ["energy", "forces"]

If you want to use ``AtomizationEnergyNode``, compute the energies of the atoms with the same method as your dataset.
For ``HEnergyNode``, approximate values are enough, because you'll also fit an energy for each element,
see :doc:`/examples/minimal_workflow`.

Finding bad data
----------------

A few bad systems can spoil your training. Let's first look for atoms that are almost on top of each other,
and move those systems to their own split::

    from hippynn.pretraining import calculate_min_dists

    min_dists = calculate_min_dists(
        database.arr_dict, dist_hard_max=5.0, species_name="species", positions_name="coordinates"
    )
    close = min_dists < 0.5
    if close.any():
        database.make_explicit_split_bool("close_contacts", close)

If your systems are periodic, also pass ``cell_name``.
To remove very large energies or forces, use :meth:`~hippynn.databases.Database.remove_high_property`::

    database.remove_high_property("energy", atomwise=False, norm_per_atom=True, species_key="species", std_factor=10)
    database.remove_high_property(
        "forces", atomwise=True, species_key="species", norm_axis=2, cut=1000.0, std_factor=None
    )

``cut`` is how far from the mean a value can be, in the units of your data, and ``std_factor`` is the same in
standard deviations. hippynn moves the outliers to splits whose names start with ``failed_``.
Take a look at them before you decide to leave them out, and don't remove outliers from a benchmark.

Do all of this before you make the splits for training. For a full script, see `close_contact_finding.py`_.

.. _close_contact_finding.py: https://github.com/lanl/hippynn/blob/development/examples/close_contact_finding.py

Splits
------

You need a ``train`` split to train on, and a ``valid`` split to decide which model is the best.
You'll usually also want a ``test`` split, which hippynn evaluates at the end::

    database.make_trainvalidtest_split(test_size=0.1, valid_size=0.1)

The sizes can be fractions or numbers of systems. The split is random, but you get the same one again with the same
``seed``. If you don't need to change the data first, pass ``test_size`` and ``valid_size`` when you create the database.

Be careful with data from simulations. Systems from the same trajectory look very much alike, so with a random split
your test error will be too low. Keep each trajectory in one split with
:meth:`~hippynn.databases.Database.make_explicit_split_bool`, and finish with ``database.split_the_rest("train")``.

Saving the result
-----------------

So that you don't have to do all of this again, write the split database to a file and open that::

    database = database.make_database_cache("prepared.npz")

The file has the splits and all of your changes, so hippynn can reload it if you restart a training.
To open it in another script, you'll need ``auto_split=True``, and ``allow_unfound=True`` to load the
arrays which mark the splits::

    database = NPZDatabase(
        "prepared.npz",
        inputs=["species", "coordinates"],
        targets=["energy", "forces"],
        seed=0,
        auto_split=True,
        allow_unfound=True,
    )

If you only want to write a file, use ``database.write_npz`` or ``database.write_h5``. To use your data in another code,
:func:`~hippynn.databases.write_extxyz` writes extended xyz files.
If you're working with a large dataset, take a look at how `convert_ani1x.py`_ and `convert_matPES.py`_ do it.

.. _convert_ani1x.py: https://github.com/lanl/hippynn/blob/development/examples/convert_ani1x.py
.. _convert_matPES.py: https://github.com/lanl/hippynn/blob/development/examples/convert_matPES.py
