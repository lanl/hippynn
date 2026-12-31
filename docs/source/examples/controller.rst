Controller
==========

How to define a controller for more customized control of the training process.
We assume that there is a set of :class:`~hippynn.experiment.assembly.TrainingModules` assembled, called ``training_modules``,
and a :class:`~hippynn.databases.Database`-like object called ``database`` that has been constructed.

The following snippet shows how to set up a controller using a custom scheduler or optimizer::

    from hippynn.experiment.controllers import RaiseBatchSizeOnPlateau, PatienceController

    optimizer = torch.optim.Adam(training_modules.model.parameters(),lr=1e-3)

    scheduler =  RaiseBatchSizeOnPlateau(optimizer=optimizer,
                                         max_batch_size=80,
                                         patience=5)

    controller = PatienceController(optimizer=optimizer,
                                    scheduler=scheduler,
                                    batch_size=10,
                                    eval_batch_size=512,
                                    max_epochs=1000,
                                    termination_patience=20,
                                    fraction_train_eval=0.1,
                                    stopping_key=early_stopping_key,
                                    )

    experiment_params = hippynn.experiment.SetupParams(
        controller = controller,
        device='cpu'
    )

The role of the controller is to govern the dynamics of training outside of the concerns
of the optimizer (how to perform parameter updates) and the scheduler (how to modify the
optimizer). The controller reports when to stop training.

If you'd like to see what else you can change when you train, see :doc:`/user_guide/training`.

Training also stops, with an error, if the training loss is NaN or infinite. The optimizer does not use
such a loss. The error names the epoch, the batch, and the targets, predictions, or terms of the loss
where the value first appears. Checkpoints which were already saved are kept.
