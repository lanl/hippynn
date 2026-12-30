More Training Features
======================

:doc:`/examples/minimal_workflow` takes you through all of the steps to train a model. This page is about what else you can
do once that works. We'll use the names from that example, such as ``network``, ``henergy`` and ``training_modules``.

More losses
-----------

Besides ``MSELoss`` and ``MAELoss``, you can use ``HuberLoss``, ``Rsq``, ``MeanSq``, ``Std`` and ``Var``.
To keep the weights of the network small, add a regularization term::

    from hippynn.graphs import loss

    train_loss = rmse_energy + mae_energy + rbar + 1e-6 * loss.l2reg(network)

If some of your data matters more, see :doc:`/examples/weighted_loss`.
For how the loss connects to the model, see :doc:`/user_guide/loss_graph`.

More settings
-------------

:class:`~hippynn.experiment.SetupParams` has a few more settings that are useful::

    experiment_params = SetupParams(
        stopping_key="Error Loss",
        batch_size=64,
        max_epochs=500,
        learning_rate=1e-3,
        eval_batch_size=256,
        fraction_train_eval=0.2,
        device="cpu",
    )

- ``eval_batch_size`` can usually be larger than ``batch_size``, which makes the evaluation faster.
- ``fraction_train_eval`` is how much of the ``train`` split hippynn uses for the metrics after each epoch.
  To save time, the default is a tenth.
- ``device`` is where to train. If you leave it out, hippynn uses a GPU if you have one.

Changing the learning rate
--------------------------

With the settings above, the learning rate stays the same for all of the epochs. Often you'll want to lower it along
the way, and stop when the model doesn't get better. To do that, make a scheduler and a controller as in
:doc:`/examples/controller`, and pass ``SetupParams(controller=controller)``:

- :class:`~hippynn.experiment.controllers.RaiseBatchSizeOnPlateau` raises the batch size when your ``stopping_key``
  stops improving. Once it reaches ``max_batch_size``, it lowers the learning rate.
- :class:`~hippynn.experiment.controllers.PatienceController` ends the training after ``termination_patience``
  epochs without improvement.

You can also use the schedulers from ``torch.optim.lr_scheduler``, or pass a list of several schedulers.

Callbacks
---------

If you want to run your own code during the training, you can use callbacks. For this, we need to split
:func:`~hippynn.experiment.setup_and_train` into its two steps::

    from hippynn.experiment import setup_training, train_model

    training_modules, controller, metrics = setup_training(training_modules, experiment_params)

    def print_metric(epoch, new_best):
        print(epoch, new_best, metrics.best_metric_values["valid"]["T-RMSE"])

    def check_batch(batch_inputs, batch_model_outputs, batch_targets):
        pass

    train_model(
        training_modules, database, controller, metrics,
        callbacks=[print_metric], batch_callbacks=[check_batch], store_every=10,
    )

hippynn calls the ``callbacks`` after each epoch, and the ``batch_callbacks`` after each batch.

Saved files
-----------

hippynn saves these files in the :doc:`active directory </user_guide/concepts>`:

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

If you've seen enough, press Ctrl+C to end the training early. hippynn still goes back to the best model and tests it.
To pick up a training that was cut off, see :doc:`/examples/restarting`.

Other pages about training
--------------------------

- :doc:`/examples/plotting`: plot the predictions while the model trains.
- :doc:`/examples/lightning`: train on several GPUs or nodes.
- :doc:`/examples/hyperopt`: search for good values of the network parameters.
- :doc:`/examples/profiling` and :doc:`/user_guide/performance`: find out what is slow, and make it faster.
