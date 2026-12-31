The hippynn python package - a modular library for atomistic machine learning with pytorch.
*******************************************************************************************

We aim to provide a powerful library for the training of atomistic
(or physical point-cloud) machine learning.
We want entry-level users to be able to efficiently train models
to millions of datapoints, and a modular structure for extensions and contribution.

While hippynn's development so-far has centered around the HIP-NN architecture, don't let that
discourage you if you are performing research with another model.
Get in touch, and let's work together to provide a high-quality implementation of your work,
either as a contribution or an interface extension to your own package.

Features:
=========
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

Graph level API for simple and flexible construction of models from pytorch components.
---------------------------------------------------------------------------------------

- Build models based on the abstract physics/mathematics of the problem,
  without having to think about implementation details.
- Graph nodes support native python syntax, for example different forms of loss can be directly added.
- Link predicted values in the model with a database entry to compare predicted and true values
- IndexType logic records metadata about tensor structure, and provides
  automatic conversion to compatible structures when possible.
- Graph API is independent of module implementation.

Plot level API for tracking your training.
----------------------------------------------------------
- Using the graph API, define quantities to evaluate before, during, or after training as
  figures using matplotlib.

Databases
----------------------------------------------------------
- Load data from numpy arrays, HDF5 files (pyanitools format), FitSNAP JSON files, and any format ASE can read.
- Split, filter, and cache datasets, and write them to npz, h5, and extended xyz files.

Training & Experiment API
----------------------------------------------------------
- Integrated with graph level API
- Pretty-printing loss metrics, generating plots periodically
- Callbacks, checkpointing and restarting
- Control of the batch size, learning rate and early stopping
- Training on several GPUs or nodes with PyTorch Lightning

Using trained models
----------------------------------------------------------
- Predict any quantity in the graph, for arrays or for a whole database.
- Combine models into an ensemble with the mean and standard deviation of the predictions.
- Molecular dynamics and geometry optimization for batches of systems, on the CPU or GPU.
- Coarse graining of trajectories, and training and simulation of coarse-grained models.
- Save graphs to pickle, pytorch, json, or yaml files.

Custom Kernels for fast execution
----------------------------------------------------------
- Certain operations are not efficiently written in pure pytorch, we provide
  alternative implementations with ``triton``, ``cupy``, ``numba``, Metal (on Apple GPUs),
  and sparse pytorch operations.
- These are directly linked in with pytorch Autograd -- use them like native pytorch functions.
- These provide advantages in memory footprint and speed
- Includes CPU and GPU execution for custom kernels

Interfaces to other codes
----------------------------------------------------------
- ASE: Define ``ASE`` calculators based on the graph-level API.
- PYSEQM: Use ``PYSEQM`` calculations as nodes in a graph.
- SchNetPack: Use ``schnetpack`` models as nodes in a graph.
- LAMMPS: Use models from ``hippynn`` in LAMMPS via the MLIAP Unified interface.

Installation Instructions
^^^^^^^^^^^^^^^^^^^^^^^^^

We recommend installation from source, although you can also get hippynn
from conda and pypi, see `the documentation section on installation <doc_install_>`_.
A base installation of hippynn only requires
pytorch (`installation instructions <pytorch_install_>`_) and
numpy (`installation instructions <numpy_install_>`_).
We recommend you install these first using your package manager of choice,
then proceed to install hippynn.

.. _pytorch_install: https://pytorch.org/get-started/locally/
.. _numpy_install: https://numpy.org/install/


Install hippynn from source:
----------------------------

For detailed instructions, see `the documentation section on installation <doc_install_>`_.

.. _doc_install: https://lanl.github.io/hippynn/installation.html

Clone the hippynn repository and navigate into it, e.g.::

    $ git clone https://github.com/lanl/hippynn.git
    $ cd hippynn
    $ pip install -e .

The ``-e`` specifies an editable install, that is, python will import hippynn from
the current directory, which will allow you to tinker with hippynn if you so choose.

If numpy and pytorch are not currently installed, this command will install them using `pip`.

Once hippynn is installed, you can proceed to add optional packages as needed for
various extended functionality.

Documentation
=============

Please see https://lanl.github.io/hippynn/ for the latest documentation.

- If you're new to hippynn, start with the `minimal workflow <https://lanl.github.io/hippynn/examples/minimal_workflow.html>`_,
  which takes you from input nodes to a trained model.
- To learn how the library works, read the `user guide <https://lanl.github.io/hippynn/user_guide/index.html>`_.
- If you have a specific task in mind, look for it in the `example snippets <https://lanl.github.io/hippynn/examples/index.html>`_.
- To see complete programs, look at the `example scripts <examples/README.md>`_ in this repository.

You can also build the documentation locally, see `docs/README.txt <docs/README.txt>`_

Other things
============

We are currently under development. At the moment you should be prepared for breaking changes -- keep track
of what version you are using if you need to maintain consistency.

If you are using hippynn in your work, please cite this repository and the
`HIP-NN paper <https://doi.org/10.1063/1.5011181>`_:

.. code:: bibtex

  @article{hippynn,
      author = {Lubbers, Nicholas and Smith, Justin S. and Barros, Kipton},
      title = {Hierarchical modeling of molecular energies using a deep neural network},
      journal = {The Journal of Chemical Physics},
      volume = {148},
      number = {24},
      pages = {241715},
      year = {2018},
      month = {03},
      issn = {0021-9606},
      doi = {10.1063/1.5011181},
      eprint = {https://pubs.aip.org/aip/jcp/article-pdf/doi/10.1063/1.5011181/16654049/241715_1_online.pdf},
  }

See `https://lanl.github.io/hippynn/bibliography.html <https://lanl.github.io/hippynn/bibliography.html>`_ for other references.

See `AUTHORS.txt <AUTHORS.txt>`_ for information on authors.

See `LICENSE.txt <LICENSE.txt>`_ for licensing information. hippynn is licensed under the BSD-3 license.

See `COPYRIGHT.txt <COPYRIGHT.txt>`_ for copyright information.

Triad National Security, LLC (Triad) owns the copyright to hippynn, which it identifies as project number LA-CC-19-093.

Copyright 2019. Triad National Security, LLC. All rights reserved.
This program was produced under U.S. Government contract 89233218CNA000001 for Los Alamos
National Laboratory (LANL), which is operated by Triad National Security, LLC for the U.S.
Department of Energy/National Nuclear Security Administration. All rights in the program are
reserved by Triad National Security, LLC, and the U.S. Department of Energy/National Nuclear
Security Administration. The Government is granted for itself and others acting on its behalf a
nonexclusive, paid-up, irrevocable worldwide license in this material to reproduce, prepare
derivative works, distribute copies to the public, perform publicly and display publicly, and to permit
others to do so.

