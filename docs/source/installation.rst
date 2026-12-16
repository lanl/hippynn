Installation
============


Requirements
^^^^^^^^^^^^

Requirements:
    * Python_ >= 3.14
    * pytorch_ >= 2.15
    * numpy_

Recommended Optional Dependencies:
    * triton_ (recommended, for improved GPU performance)
    * numba_ (recommended, for improved CPU/GPU performance)
    * ASE_ (for usage with ase and other misc. features)
    * matplotlib_ (for plotting)
    * h5py_ (for loading ani-h5 datasets)

Other Optional Dependencies:
    * cupy_ (alternative for accelerating GPU performance)
    * tqdm_ (for progress bars)
    * graphviz_ (for visualizing model graphs)
    * pytorch-lightning_ (for distributed training)
    * opt_einsum_ (backend for accelerating some pytorch operations)
    * scipy_ (for KD-tree pair finders and molecular dynamics analysis)
    * MDAnalysis_ (for reading molecular dynamics trajectories)
    * cattrs_ and pyyaml_ (for graph serialization)

Interfacing codes:
    * ASE_
    * PYSEQM_
    * LAMMPS_

.. _triton: https://triton-lang.org/
.. _numpy: https://numpy.org/
.. _Python: http://www.python.org
.. _pytorch: http://www.pytorch.org
.. _numba: https://numba.pydata.org/
.. _cupy: https://cupy.dev/
.. _tqdm: https://tqdm.github.io/
.. _matplotlib: https://matplotlib.org
.. _graphviz: https://github.com/xflr6/graphviz
.. _h5py:  https://www.h5py.org/
.. _ASE: https://wiki.fysik.dtu.dk/ase/
.. _LAMMPS: https://www.lammps.org/
.. _PYSEQM: https://github.com/lanl/PYSEQM
.. _pytorch-lightning: https://github.com/Lightning-AI/pytorch-lightning
.. _hippynn: https://github.com/lanl/hippynn/
.. _opt_einsum: https://github.com/dgasmith/opt_einsum
.. _scipy: https://scipy.org/
.. _MDAnalysis: https://www.mdanalysis.org/
.. _cattrs: https://catt.rs/
.. _pyyaml: https://pyyaml.org/

Installation Instructions
^^^^^^^^^^^^^^^^^^^^^^^^^

We recommend installing hippynn from source for the latest features as well as
the example and test suites.


Install hippynn using pip
-------------------------
Minimal Install using pip::

    $ pip install hippynn

All optional dependencies with pip::

    $ pip install hippynn[full]

On a recent mac with zsh instead of bash, this command must be escaped as::

    % pip install hippynn\[full\]

Install hippynn using conda
---------------------------
Install using conda::

    $ conda install -c conda-forge hippynn


Installing hippynn from source
------------------------------

Installing hippynn from source is an easy process.
hippynn is written in pure python, so you will not need to worry about
having compilers or interpreters for additional languages.

.. _pytorch_install: https://pytorch.org/get-started/locally/
.. _numpy_install: https://numpy.org/install/

Clone the hippynn_ repository and navigate into it, e.g.::

    $ git clone https://github.com/lanl/hippynn.git
    $ cd hippynn
    $ pip install -e .

The ``-e`` specifies an editable install, that is, python will import hippynn from
the current directory, which will allow you to tinker with hippynn if you so choose.

If numpy and pytorch are not currently installed, this command will install them using `pip`.

Once hippynn is installed, you can proceed to add optional packages as needed for
various extended functionality.

Install Dependencies using conda
******************************************
To get all dependencies from conda instead, create a conda environment from ``environment.yml``
before installing hippynn. It uses the conda-forge channel and conda's package names,
some of which differ from pip's (``pytorch`` for ``torch``, ``python-graphviz`` for ``graphviz``)::

    $ conda env create -f environment.yml
    $ conda activate hippynn
    $ pip install -e .

Use ``conda env create -n <name> -f environment.yml`` for a different environment name.

.. note::
  ``cupy`` and ``triton`` need a CUDA GPU. For a cpu-only install, such as on a mac,
  remove them from ``environment.yml``.

Install Optional Dependencies using pip
******************************************

Pip will have already checked for the minimum requirements when you performed::

    $ pip install -e .


If you would like to get all optional dependencies from pip::

    $ pip install -e .[full]

On a recent mac with zsh instead of bash, this command must be escaped as::

    % pip install -e .\[full\]



Note on installing cupy with conda
-----------------------------------

When using conda, sometimes both pytorch and cupy try to install cuda toolkit components,
but using different and conflicting mechanisms. If you encounter difficulties with using
a GPU after installing cupy, we recommend trying uninstalling it from conda and installing
it from pypi. `Link to cupy installation instructions <cupy_install_>`_

.. _cupy_install: https://docs.cupy.dev/en/stable/install.html#installing-cupy-from-pypi

Misc. Notes
-----------

- The dependencies and the groups of optional dependencies (``full``, ``tests``, ``docs``)
  are listed in ``pyproject.toml``.

