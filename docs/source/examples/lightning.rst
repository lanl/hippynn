Pytorch Lightning module
========================


Hippynn incldues support for distributed training using `pytorch-lightning`_.
This can be accessed using the :class:`hippynn.experiment.HippynnLightningModule` class.
The class has two class-methods for creating the lightning module using the same
types of arguments that would be used for an ordinary hippynn experiment.
These are :meth:`~hippynn.experiment.HippynnLightningModule.from_experiment_setup`
and :meth:`~hippynn.experiment.HippynnLightningModule.from_train_setup`.
Alternatively, you may construct and supply the arguments for the module yourself.

To continue training from a checkpoint file, load the module, and pass the file to the trainer::

    from hippynn.experiment import HippynnLightningModule
    module = HippynnLightningModule.load_from_checkpoint("path/to/file.ckpt")
    trainer.fit(module, datamodule=datamodule, ckpt_path="path/to/file.ckpt")

You can also make predictions with the loaded model::

    predictor = hippynn.graphs.Predictor.from_graph(module.model)

The nodes are saved in the same way as with :func:`hippynn.savegraph`.
If your graph isn't compatible with that function, see the documentation of
:meth:`~hippynn.experiment.HippynnLightningModule.load_from_checkpoint`.

.. _pytorch-lightning: https://github.com/Lightning-AI/pytorch-lightning

