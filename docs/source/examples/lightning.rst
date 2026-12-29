Pytorch Lightning module
========================


Hippynn incldues support for distributed training using `pytorch-lightning`_.
This can be accessed using the :class:`hippynn.experiment.HippynnLightningModule` class.
The class has two class-methods for creating the lightning module using the same
types of arguments that would be used for an ordinary hippynn experiment.
These are :meth:`~hippynn.experiment.HippynnLightningModule.from_experiment_setup`
and :meth:`~hippynn.experiment.HippynnLightningModule.from_train_setup`.
Alternatively, you may construct and supply the arguments for the module yourself.

A checkpoint file contains everything needed to load the module::

    from hippynn.experiment import HippynnLightningModule
    module = HippynnLightningModule.load_from_checkpoint("path/to/file.ckpt")

To continue training, also pass the file to the lightning trainer, as in
``trainer.fit(module, datamodule=datamodule, ckpt_path="path/to/file.ckpt")``.

The model, losses, optimizers, schedulers, and controller are described in plain text by the hyperparameter
``structure``. This requires that all nodes in the graphs support serialization,
see :func:`~hippynn.serializer.savegraph`, and that the settings of the optimizers and schedulers are plain values, such as numbers.
For example, a ``LambdaLR`` with a function can't be described. In these cases, a warning is given, and these objects need to be passed to
:meth:`~hippynn.experiment.HippynnLightningModule.load_from_checkpoint` as keyword arguments.

.. _pytorch-lightning: https://github.com/Lightning-AI/pytorch-lightning

