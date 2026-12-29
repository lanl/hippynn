Training
========

If this is your first time training a model, start with :doc:`/examples/minimal_workflow`, which goes through all of
the steps. Here, we look at the choices you have along the way.

Let's assume you have a ``network`` and an energy node ``henergy``, as in :doc:`/user_guide/networks_and_targets`.

Losses
------

Losses are nodes too, so you can combine them with ordinary python math::

    from hippynn.graphs import loss

    rmse = loss.MSELoss.of_node(henergy) ** (1 / 2)
    mae = loss.MAELoss.of_node(henergy)
    rbar = loss.Mean.of_node(henergy.hierarchicality)

    train_loss = rmse + mae + rbar + 1e-6 * loss.l2reg(network)

You'll also want some metrics to follow while the model trains. hippynn prints these after each epoch,
and uses one that you choose to decide which model is the best::

    validation_losses = {"T-RMSE": rmse, "T-MAE": mae, "T-Hier": rbar, "Loss": train_loss}

You can also use ``HuberLoss``, ``Rsq``, ``MeanSq``, ``Std`` and ``Var``. If some of your data matters more,
see :doc:`/examples/weighted_loss`. For how the loss connects to the model, see :doc:`/user_guide/loss_graph`.

Assembling
----------

Next, we turn the nodes into pytorch modules with :func:`~hippynn.experiment.assemble_for_training`. It also finds out
which arrays you need, so we can pass that on to the database::

    from hippynn.experiment import assemble_for_training

    training_modules, db_info = assemble_for_training(train_loss, validation_losses)
    database = hippynn.databases.DirectoryDatabase(
        directory="datasets/qm7_processed", name="data-qm7", seed=0, test_size=0.1, valid_size=0.1, **db_info
    )

You can get the model itself as ``training_modules.model``. If you'd like plots of the predictions,
pass a ``plot_maker``, see :doc:`/examples/plotting`.

Initial energies
----------------

Most of the energy of a system usually comes from which atoms are in it, and only a small part from how they interact.
Before you train, let's fit the first part, with one energy for each element::

    from hippynn.pretraining import hierarchical_energy_initialization

    hierarchical_energy_initialization(henergy, database, trainable_after=False)

This uses the training split, so split your database first. It also scales down the initial weights for the
interactions. With ``trainable_after=False``, the energies of the elements stay fixed while you train.

For an ``AtomizationEnergyNode``, there's nothing to fit, so this only scales the weights.
For charges, use :func:`~hippynn.pretraining.hierarchical_charge_initialization`.

Settings
--------

Now you're ready to train. The simplest way is to put your settings in :class:`~hippynn.experiment.SetupParams`::

    from hippynn.experiment import SetupParams, setup_and_train

    setup_params = SetupParams(
        stopping_key="T-RMSE",
        batch_size=64,
        eval_batch_size=256,
        max_epochs=500,
        learning_rate=1e-3,
        optimizer=torch.optim.Adam,
        device="cpu",
    )
    setup_and_train(training_modules, database, setup_params, directory="my_model")

- ``stopping_key`` is the name of the metric that decides which model is the best.
- ``eval_batch_size`` can usually be larger than ``batch_size``, which makes the evaluation faster.
- ``device`` is where to train. If you leave it out, hippynn uses a GPU if you have one.

To save time, hippynn only uses a tenth of the ``train`` split for the metrics after each epoch.
You can change that with ``fraction_train_eval``.

With these settings, the learning rate stays the same for all 500 epochs. Often you'll want to lower it along the way,
and stop when the model doesn't get better. To do that, make a scheduler and a controller as in
:doc:`/examples/controller`, and pass ``SetupParams(controller=controller)``:

- :class:`~hippynn.experiment.controllers.RaiseBatchSizeOnPlateau` raises the batch size when your ``stopping_key``
  stops improving. Once it reaches ``max_batch_size``, it lowers the learning rate.
- :class:`~hippynn.experiment.controllers.PatienceController` ends the training after ``termination_patience``
  epochs without improvement.

We recommend starting with a small batch size, such as 32 or 64, and setting ``max_batch_size`` to what fits in memory.
You can also use the schedulers from ``torch.optim.lr_scheduler``, or pass a list of several schedulers.

Callbacks
---------

If you want to run your own code during the training, you can use callbacks. For this, we need to split
:func:`~hippynn.experiment.setup_and_train` into its two steps, :func:`~hippynn.experiment.setup_training`
and :func:`~hippynn.experiment.train_model`::

    from hippynn.experiment import setup_training, train_model

    training_modules, controller, metrics = setup_training(training_modules, setup_params)

    def print_metric(epoch, new_best):
        print(epoch, new_best, metrics.best_metric_values["valid"]["T-RMSE"])

    def check_batch(batch_inputs, batch_model_outputs, batch_targets):
        pass

    with hippynn.active_directory("my_model"):
        train_model(
            training_modules, database, controller, metrics,
            callbacks=[print_metric], batch_callbacks=[check_batch], store_every=10,
        )

hippynn calls the ``callbacks`` after each epoch, and the ``batch_callbacks`` after each batch.

Files and restarting
--------------------

hippynn saves these files in the :doc:`active directory </user_guide/concepts>`, here ``my_model``:

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - File
     - Contents
   * - ``experiment_structure.pt``
     - The graphs for the model, the loss, and the evaluator
   * - ``best_model.pt``
     - Parameters of the best model
   * - ``best_checkpoint.pt``
     - Parameters, optimizer, controller, and metrics at the best model
   * - ``model_epoch_N.pt``, ``checkpoint_epoch_N.pt``
     - The same, every ``store_every`` epochs
   * - ``training_metrics.pt``
     - All metrics during the training
   * - ``plots/``
     - Metrics over time, and the figures of the plot maker

If your job ran out of time, you can pick up from the best model so far::

    from hippynn.experiment import load_checkpoint_from_active_directory, train_model

    with hippynn.active_directory("my_model", create=False):
        check = load_checkpoint_from_active_directory(restart_db=True)
        train_model(**check, callbacks=None, batch_callbacks=None)

With ``restart_db=True``, hippynn opens the database again from its files. It doesn't repeat changes that you made
to the arrays in your script. If you made some, leave out ``restart_db``, prepare the database yourself, and
add ``database=database`` to the arguments of ``train_model``.
For the details, or to move to another device, see :doc:`/examples/restarting`.

If you've seen enough, press Ctrl+C to end the training early. hippynn still goes back to the best model and tests it.

Several GPUs
------------

To train on several GPUs or nodes, you can use PyTorch Lightning with the same objects as before::

    from hippynn.experiment import HippynnLightningModule
    import pytorch_lightning as pl

    lightmod, datamodule = HippynnLightningModule.from_experiment_setup(training_modules, database, setup_params)
    trainer = pl.Trainer(accelerator="cpu", devices=1, max_epochs=500)
    trainer.fit(model=lightmod, datamodule=datamodule)

Set ``accelerator`` and ``devices`` to match your machine. Plot makers and callbacks don't work here yet.
See :doc:`/examples/lightning` and the `lightning examples`_, one of which splits a large dataset into a part for
each process.

.. _lightning examples: https://github.com/lanl/hippynn/tree/development/examples/lightning_examples

If your training is slower than you'd like, see :doc:`/examples/profiling` and :doc:`/user_guide/performance`.
