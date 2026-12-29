Networks and Targets
====================

To build a model, you'll need input nodes, a network which computes features for each atom,
and target nodes which turn those features into predictions. Here's a model for energies and forces::

    from hippynn.graphs import inputs, networks, targets, physics

    species = inputs.SpeciesNode(db_name="Z")
    positions = inputs.PositionsNode(db_name="R")

    network_params = {
        "possible_species": [0, 1, 6, 7, 8, 16],
        "n_features": 20,
        "n_sensitivities": 20,
        "dist_soft_min": 1.6,
        "dist_soft_max": 10.0,
        "dist_hard_max": 12.5,
        "n_interaction_layers": 2,
        "n_atom_layers": 3,
    }

    network = networks.Hipnn("hipnn_model", (species, positions), module_kwargs=network_params)
    henergy = targets.HEnergyNode("HEnergy", network, db_name="T")
    force = physics.GradientNode("forces", (henergy, positions), sign=-1, db_name="F")

These parameters suit the QM7 dataset, with positions in Bohr.
To get from here to a trained model, see :doc:`/examples/minimal_workflow`.

Choosing a network
------------------

If you're not sure which network to use, start with ``Hipnn``. It's the fastest, and a good baseline.

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Node
     - Description
   * - :class:`~hippynn.graphs.nodes.networks.Hipnn`
     - HIP-NN :cite:`lubbers2018hierarchical`. Messages depend on the distances between atoms.
   * - :class:`~hippynn.graphs.nodes.networks.HipnnVec`
     - HIP-NN-TS :cite:`chigaev2023lightweight` with vector messages, :math:`l=1`.
   * - :class:`~hippynn.graphs.nodes.networks.HipnnQuad`
     - HIP-NN-TS with vector and quadratic messages, :math:`l=2`.
   * - :class:`~hippynn.graphs.nodes.networks.HipHopnn`
     - HIP-HOP-NN :cite:`allen2026optimal`, with higher order tensor messages. Its API and defaults may still change.

The tensor networks see more of the geometry around each atom, but they cost more time and memory.
The more data you have, the more they improve on ``Hipnn`` :cite:`allen2026optimal`.
To try one, you only need to change the class.

``HipHopnn`` has two more parameters: ``l_max`` is the highest order of the tensors, and ``n_max``
is how many of them it multiplies together. The defaults, 3 and 4, are also the largest values you can use.

Network parameters
------------------

These go in ``module_kwargs``:

``possible_species``
    The atomic numbers in your data. Start the list with ``0``, which marks blank atoms.

``n_features``
    The width of the network. For a small dataset with one element, about 10 may be enough. For many organic
    molecules, try 128 or more. You can also pass a list, with the width for each interaction layer::

        network_params = {**network_params, "n_features": [32, 16]}

``n_sensitivities``
    The number of radial functions of the distance. 20 is a common choice.

``dist_soft_min``, ``dist_soft_max``
    The centers of the first and the last of these functions.
    Set ``dist_soft_min`` near the shortest distance in your data.
    If two atoms get closer than the first function can see, hippynn warns you.

``dist_hard_max``
    The cutoff for the interactions. Make it larger than ``dist_soft_max``.

``n_interaction_layers``
    How many times atoms pass messages to their neighbors. You'll usually want one or two.

``n_atom_layers``
    The number of layers for each atom after each interaction. Three is typical.

Give the distances in the unit of your positions, see :doc:`/user_guide/units`.
If your model is too slow, try a shorter cutoff. In a dense system, the number of pairs grows with its cube.
As a starting point, here are some values from the example scripts:

.. list-table::
   :header-rows: 1

   * - Script
     - Unit
     - Soft min, soft max, hard max
     - Features
     - Interaction layers
   * - `QM7_example.py`_
     - Bohr
     - 1.6, 10, 12.5
     - 20
     - 2
   * - `ani1x_training.py`_
     - Angstrom
     - 0.75, 6, 6.5
     - 128
     - 2
   * - `ani_aluminum_example.py`_
     - Angstrom
     - 1.25, 7, 7.5
     - 10
     - 1

.. _QM7_example.py: https://github.com/lanl/hippynn/blob/development/examples/QM7_example.py
.. _ani1x_training.py: https://github.com/lanl/hippynn/blob/development/examples/ani1x_training.py
.. _ani_aluminum_example.py: https://github.com/lanl/hippynn/blob/development/examples/ani_aluminum_example.py

To search for good values automatically, see :doc:`/examples/hyperopt`.

Energies
--------

For most energies, use :class:`~hippynn.graphs.nodes.targets.HEnergyNode`, as in the model above.
It predicts ``henergy.atom_energies``, and adds them up to get ``henergy.system_energy``.

The energy has one term from before the first interaction, and one from after each interaction.
The first term is just an energy for each element. You can fit it to your data before you train,
see :doc:`/user_guide/training`.

If you want the energy of an isolated atom to be exactly zero, use
:class:`~hippynn.graphs.nodes.targets.AtomizationEnergyNode` :cite:`zhang2024including`::

    energy = targets.AtomizationEnergyNode("Energy", network, db_name="T")

In that case, your database needs atomization energies, see :doc:`/user_guide/preparing_data`.

For forces, take the gradient of the energy with ``sign=-1``, as we did above. If your dataset has gradients,
use ``sign=+1``. See :doc:`/examples/forces`.

You can also predict several energies at once, for example for excited states.
Your array then needs the shape ``(n_systems, n_target)``::

    energies = targets.HEnergyNode("E", network, module_kwargs={"n_target": 2}, db_name="E")

For transition dipoles and couplings between states, see :doc:`/examples/excited_states`.

Charges
-------

To predict a value for each atom, use :class:`~hippynn.graphs.nodes.targets.HChargeNode`.
You can train it to charges, or if you only have dipoles, to the dipole of the predicted charges::

    charge = targets.HChargeNode("HCharge", network, db_name="Q")
    dipole = physics.DipoleNode("dipole", (charge, positions), db_name="D")

You can also add the electrostatic energy of these charges to the energy of the network.
This needs every pair of atoms in the system, so let's give it a pair finder without a cutoff::

    import ase.units
    from hippynn.graphs.nodes.indexers import acquire_encoding_padding
    from hippynn.graphs.nodes.pairs import OpenPairIndexer

    encoder, padding = acquire_encoding_padding(species, species_set=None)
    all_pairs = OpenPairIndexer("all_pairs", (positions, encoder, padding), dist_hard_max=None)
    coulomb = physics.CoulombEnergyNode(
        "coulomb",
        (charge, all_pairs, species),
        energy_conversion_factor=ase.units.Hartree * ase.units.mol / ase.units.kcal,
    )

    energy = henergy.system_energy + coulomb.system_energies
    energy.db_name = "E"

``energy_conversion_factor`` is the Coulomb constant in the units of your data. Here it's 627.5, for energies in kcal/mol
and positions in Bohr. In atomic units it's 1.

This doesn't work for periodic systems. For those, try
:class:`~hippynn.graphs.nodes.physics.ScreenedCoulombEnergyNode`, which has a cutoff and can use the pairs
of the network. If you want charges that respond to the whole system, see :doc:`/examples/cheq`.

Bonds
-----

To predict a value for each pair of atoms, such as a bond order, use
:class:`~hippynn.graphs.nodes.targets.HBondNode` :cite:`magedov2021bond`.
Your array needs the shape ``(n_systems, n_atoms_max, n_atoms_max, 1)``::

    bond_params = {
        "n_dist": 20,
        "dist_soft_min": 1.6,
        "dist_soft_max": 5.0,
        "dist_hard_max": 6.0,
        "symmetric": True,
        "positive": True,
    }
    bond = targets.HBondNode("bonds", network, module_kwargs=bond_params, db_name="B")

The node uses the pairs that the network found, so keep its cutoff at or below that of the network.
If your values change sign when you exchange the two atoms, use ``antisymmetric=True``,
and leave out ``symmetric`` and ``positive``.

Hierarchicality
---------------

Ideally, each term :math:`E_n` of the energy is a small correction to the one before.
The hierarchicality tells you if that's the case:

.. math::

    R = \sum_n \frac{E_{n+1}^2}{E_{n+1}^2 + E_n^2}

This is small if the terms shrink from one level to the next. If it's unusually large for some system, the
prediction may be less reliable. You can also regularize the model by adding it to the loss::

    from hippynn.graphs import loss

    rbar = loss.Mean.of_node(henergy.hierarchicality)
    train_loss = loss.MSELoss.of_node(henergy) ** (1 / 2) + loss.MAELoss.of_node(henergy) + rbar

``hierarchicality`` computes the ratio for each atom, and adds them up over the system. There are two other versions:
``mol_hier`` takes the ratio for each system, and ``batch_hier`` for the whole batch.
``batch_hier`` is a single number, so use ``henergy.batch_hier.pred`` in the loss.
If you switch, adjust the weight in the loss, because their sizes are different.
