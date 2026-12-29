Checking a Model
================

Some laws hold for the energy of any system. For instance, it does not change when the system
is rotated or when its atoms are renumbered, and the energies of two distant systems add up.
:func:`~hippynn.experiment.check_up` tests a model against such laws, and warns when one is broken.
It needs no labels, so it can be used before or after training, or after changing a graph::

    from hippynn.experiment import check_up

    check_up(henergy, database)

Passing the check-up does not mean that a model is accurate. A broken law usually means that there is
an error in the model or in how its inputs are arranged. Some models break a law on purpose:
see :func:`~hippynn.experiment.check_up` for the list of laws.
