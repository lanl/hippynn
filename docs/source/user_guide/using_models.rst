Using a Trained Model
=====================

Once you have a trained model, you can make predictions with it, run simulations, or build on top of it.

Loading a model
---------------

Let's assume you trained a model in the directory ``my_model``. You can load the best one, and then find its nodes
by their ``name`` or ``db_name``::

    import hippynn

    with hippynn.active_directory("my_model", create=False):
        model = hippynn.load_model_from_active_directory(model_device="cpu")

    energy = model.unique_node_from_name("T")
    positions = model.unique_node_from_name("R")

The ``model`` is a :class:`~hippynn.graphs.GraphModule`, which is a pytorch module.
You can also build new nodes from it. For example, if you only trained to energies, you can still get the forces::

    from hippynn.graphs import GraphModule, physics

    force = physics.GradientNode("force", (energy, positions), sign=-1, db_name="F")
    model = GraphModule(model.input_nodes, [energy, force])

Predictions
-----------

To make predictions, build a :class:`~hippynn.graphs.Predictor`, and pass it your arrays by their ``db_name``.
If you have a lot of systems, use ``batch_size`` to save memory::

    from hippynn.graphs import Predictor

    predictor = Predictor.from_graph(model, model_device="cpu")
    outputs = predictor(Z=species_array, R=positions_array, batch_size=128)
    outputs["T"], outputs["F"]

If your data is in a database, ``predictor.apply_to_database(database)`` gives you the outputs for each split.
The results are on the CPU, unless you choose another ``return_device``. For more, see :doc:`/examples/predictor`.

If the predictions for a whole split don't fit in memory, you can go through them one batch at a time. For example,
let's write the forces of each batch to a file::

    for i, outputs in enumerate(predictor.db_split_iterator(database, "test", batch_size=128)):
        torch.save(outputs["F"], f"forces_{i}.pt")

ASE
---

If you use ``ase``, you can make a calculator from the energy node. It gives you the energy, forces and stress::

    from ase import units
    from hippynn.interfaces.ase_interface import HippynnCalculator

    calc = HippynnCalculator(energy, en_unit=units.kcal / units.mol, dist_unit=units.Bohr)

Set ``en_unit`` and ``dist_unit`` to the units you trained with. The calculator converts the results to eV and Angstrom.

If you need double precision, call ``calc.to(torch.float64)``. This also converts ``model``, because they share
their parameters. For more, see :doc:`/examples/ase_calculator`, and `ase_example.py`_ for a simulation.

LAMMPS
------

For simulations on many processors, LAMMPS is usually the best choice. :doc:`/examples/mliap_unified` shows how to save your
model for ``pair_style mliap unified``. You'll need LAMMPS built with python and the ML-IAP package.

Molecular dynamics
------------------

You can also run simulations in hippynn itself, with many systems at once, using :mod:`hippynn.molecular_dynamics`.
Each input of the model gets a :class:`~hippynn.molecular_dynamics.Variable`, with its data and an updater
which changes it at each step. Let's move the positions, and keep the species as they are::

    from hippynn.molecular_dynamics import MolecularDynamics, NullUpdater, Variable, VelocityVerlet

    position_variable = Variable(
        name="position",
        data={
            "position": positions_array,
            "velocity": torch.zeros_like(positions_array),
            "acceleration": torch.zeros_like(positions_array),
            "mass": masses,
        },
        model_input_map={"R": "position"},
        updater=VelocityVerlet(
            force_db_name="F",
            force_units=units.kcal / units.mol / units.Bohr,
            position_units=units.Bohr,
        ),
        device="cpu",
    )
    species_variable = Variable(
        name="species",
        data={"species": species_array},
        model_input_map={"Z": "species"},
        updater=NullUpdater(),
        device="cpu",
    )
    dynamics = MolecularDynamics([position_variable, species_variable], predictor)
    dynamics.run(dt=0.5, n_steps=100, record_every=10)
    trajectory = dynamics.get_data()["position_position"]

A few things to keep in mind:

- Give the masses in atomic mass units, with shape ``(n_systems, n_atoms, 1)``.
- If you don't pass units, the updater assumes eV and Angstrom. The time is in fs.
- ``force_db_name`` needs to be a force. If your model predicts gradients, add a node with ``sign=-1`` first.

For a constant temperature, use ``LangevinDynamics``, with ``temperature_K`` and the friction ``frix``.
If your system is periodic, you also need the cell. `molecular_dynamics.py`_ shows how to add it, and how to
save time by reusing the pairs between steps.

The same module can compute radial and angular distribution functions, and coarse-grain a trajectory.
To train and run coarse-grained models, see the `coarse-graining examples`_.

Geometry optimization
---------------------

To relax many molecules at once, use :class:`~hippynn.optimizer.Optimizer`. The inputs of your model need the
``db_name`` values ``Z`` and ``R``, and the forces need to be one of its outputs::

    from hippynn.optimizer import FIRE, Optimizer

    optimizer = Optimizer(model, algorithm=FIRE(max_steps=200, fmax=0.05), force_key="F", force_sign=1, device="cpu")
    relaxed_positions, last_outputs = optimizer(species_array, positions_array)

If your model outputs gradients, use ``force_sign=-1``. You can also try ``BFGSv3``.
This doesn't work for periodic systems, because you can't pass the cell. For those, use the
calculator above with the optimizers in ``ase``.

Ensembles
---------

To see how much you can trust a prediction, you can train a few models and check if they agree.
:func:`~hippynn.graphs.make_ensemble` combines them into one::

    ensemble, info = hippynn.graphs.make_ensemble([model_1, model_2, model_3])
    ensemble_energy = ensemble.unique_node_from_name("ensemble_T")
    ensemble_outputs = Predictor.from_graph(ensemble)(Z=species_array, R=positions_array)
    ensemble_outputs["T_mean"], ensemble_outputs["T_std"], ensemble_outputs["T_all"]

Where the standard deviation is large, the models disagree, so be careful with the mean.
You can also pass a list of directories, and hippynn loads the models for you. See :doc:`/examples/ensembles`.

Saving a graph
--------------

The checkpoints from training also have the loss and other things in them. If you want a file with just the model, use::

    hippynn.savegraph(model, "model.pt")
    model = hippynn.loadgraph("model.pt")

You choose the format with the file name: ``pkl``, ``pt``, ``json`` or ``yml``. The last two are text files that you
can read, so the parameters go in a second file::

    hippynn.savegraph(model, "model.json", weights_file="weights.pt")
    model = hippynn.loadgraph("model.json", weights_file="weights.pt")

You need ``cattrs`` for this, and ``pyyaml`` for ``yml``.

.. warning::
   ``pkl`` and ``pt`` files can run code when you load them. Only load files you trust.

.. _ase_example.py: https://github.com/lanl/hippynn/blob/development/examples/ase_example.py
.. _molecular_dynamics.py: https://github.com/lanl/hippynn/blob/development/examples/molecular_dynamics.py
.. _coarse-graining examples: https://github.com/lanl/hippynn/tree/development/examples/coarse-graining
