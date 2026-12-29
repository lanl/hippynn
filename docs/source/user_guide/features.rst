hippynn Features
================


Modular set of pytorch layers for atomistic operations
----------------------------------------------------------
- Atomistic operations can be tricky to write in native pytorch.
  Most operations provided here support linear-scaling models.
- Networks: HIP-NN, HIP-NN-TS with tensor sensitivities, and HIP-HOP-NN with higher order tensor products.
- Model energy, forces, stress, charges & charge moments, bond orders, excited states, and more!
- Pair finders for open and periodic systems, including triclinic cells.
- nn.Modules are written with minimal reference to the rest of the library;
  if you want to use them in your scripts without using the rest of the features
  provided here -- no problem!

API documentation for :mod:`~hippynn.layers` and :mod:`~hippynn.networks`

Graph level API for simple and flexible construction of models from pytorch components.
---------------------------------------------------------------------------------------

- Build models based on the abstract physics/mathematics of the problem,
  without having to think about implementation details.
- Graph nodes support native python syntax, for example different forms of loss can be directly added.
- Link predicted values in the model with a database entry to compare predicted and true values
- IndexType logic records metadata about tensor structure, and provides
  automatic conversion to compatible structures when possible.
- Graph API is independent of module implementation.

API documentation for :mod:`~hippynn.graphs`

For more information on nodes and graphs, see the `graph exploration ipython notebook`_ which can also
be found in the example files.

.. _graph exploration ipython notebook: https://github.com/lanl/hippynn/blob/development/examples/graph_exploration.ipynb


Plot level API for tracking your training.
----------------------------------------------------------
- Using the graph API, define quantities to evaluate before, during, or after training as
  figures using matplotlib.

API documentation for :mod:`~hippynn.plotting`


Databases
----------------------------------------------------------
- Load data from numpy arrays, HDF5 files (pyanitools format), FitSNAP JSON files, and any format ASE can read.
- Split, filter, and cache datasets, and write them to npz, h5, and extended xyz files.

API documentation for :mod:`~hippynn.databases`, see also :doc:`this page </user_guide/databases>`


Training & Experiment API
----------------------------------------------------------
- Integrated with graph level API
- Pretty-printing loss metrics, generating plots periodically
- Callbacks, checkpointing and restarting
- Control of the batch size, learning rate and early stopping
- Training on several GPUs or nodes with PyTorch Lightning

API documentation for :mod:`~hippynn.experiment`


Using trained models
----------------------------------------------------------
- Predict any quantity in the graph, for arrays or for a whole database.
- Combine models into an ensemble with the mean and standard deviation of the predictions.
- Molecular dynamics and geometry optimization for batches of systems, on the CPU or GPU.
- Coarse graining of trajectories, and training and simulation of coarse-grained models.
- Save graphs to pickle, pytorch, json, or yaml files.

More information at :doc:`this page </user_guide/using_models>`


Custom Kernels for fast execution
----------------------------------------------------------
- Certain operations are not efficiently written in pure pytorch, we provide
  alternative implementations with ``triton``, ``cupy``, ``numba``, Metal (on Apple GPUs),
  and sparse pytorch operations.
- These are directly linked in with pytorch Autograd -- use them like native pytorch functions.
- These provide advantages in memory footprint and speed
- Includes CPU and GPU execution for custom kernels

More information at :doc:`this page </user_guide/ckernels>`

Interfaces
----------------------------------------------------------
- ASE: Define ``ase`` calculators based on the graph-level API.
- PYSEQM: Use ``pyseqm`` calculations as nodes in a graph.
- SchNetPack: Use ``schnetpack`` models as nodes in a graph.
- LAMMPS: Create a file for use as a `pair style mliap` object.

API documentation for :mod:`~hippynn.interfaces`
