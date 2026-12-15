Library Settings
================

``hippynn`` has several settings located as variables stored in :obj:`hippynn.settings`.

There are four possible sources for settings.

1. Default values
2. The file `~/.hippynnrc`, which is a standard python config file which contains
   variables under the section [GLOBALS].
3. A file specified by the environment variable `HIPPYNN_LOCAL_RC_FILE`
   which is treated the same as the user rc file.
4. Environment variables prefixed by ``HIPPYNN_``, e.g. ``HIPPYNN_DEFAULT_PLOT_FILETYPE``.
5. Arguments passed to :func:`hippynn.reload_settings`.

These three sources are checked in order, so that values in later sources overwrite values
found in earlier sources.

Some settings can be directly changed during script execution.
If possible, this is indicated in the `dynamic` column in the following table.

With ``USE_CUSTOM_KERNELS`` set to ``"auto"``, we select the first available recommended
implementation separately for each family of kernels. A package name restricts the choice to
that package, with pytorch as a fallback. For each individual kernel setting, ``"auto"``
follows this global choice, whereas a name specifies an exact implementation. For example,
``USE_CUSTOM_KERNELS = "triton"`` allows ``"triton_codegen"`` for the polynomials, but
``USE_POLYNOMIAL_KERNELS = "triton"`` does not. See :doc:`/user_guide/ckernels` for examples.

The following settings are available:

.. list-table:: Hippynn Settings Summary
   :widths: 60 100 50 25 60
   :header-rows: 1

   * - Variable
     - Meaning
     - Values
     - Default
     - Dynamic
   * - PROGRESS
     - Progress bars function during training, evaluation, and prediction
     - tqdm, none, or floating point string specifying default update rate in seconds (default 1).
     - tqdm
     - Yes, but assign this to a generator-wrapper such as ``tqdm.tqdm``, or with a python ``None`` to disable. The wrapper must accept ``tqdm`` arguments, although it technically doesn't have to do anything with them.
   * - DEFAULT_PLOT_FILETYPE
     - File type to use for plots when not explicitly specified
     - Filetypes supported by matplotlib e.g. '.pdf', '.png', '.jpg'
     - .pdf
     - Yes
   * - TRANSPARENT_PLOT
     - Whether to plot figures with a background or not. Note that transparent background does not work on all file types.
     - true, false
     - false
     - Yes
   * - USE_CUSTOM_KERNELS
     - Select a backend for the custom kernels, or use auto to choose an implementation for each family. See :doc:`/user_guide/ckernels`.
     - auto, true, false, pytorch, numba, cupy, triton
     - auto
     - Not directly, use :func:`~hippynn.custom_kernels.set_custom_kernels`
   * - WARN_LOW_DISTANCES
     - Warn if atom distances are low compared to current radial sensitivity parameters.
     - true, false
     - true
     - yes
   * - DEBUG_LOSS_BROADCAST
     - Warn if quantities in the loss broadcast badly against each other.
     - true, false
     - false
     - no
   * - DEBUG_GRAPH_EXECUTION
     - Print verbose information about the execution of a graph module. Don't turn this on unless something is going wrong inside of a GraphModule
     - true, false
     - false
     - no
   * - PYTORCH_GPU_MEM_FRAC
     - In the Lammps interface, limit the amount of memory used by pytorch. Setting this value below 1.0 can force pytorch to garbage collect before entirely depleating GPU memory, leaving room for Lammps/KOKKOS. Leaving this variable unset imposes no pytorch memory limit
     - float between 0 and 1
     - 1.0
     - no
   * - COMM_FEATURES_LAMMPS
     - In the Lammps interface, use message-passing to send network activations (features) and gradients between ranks-reduces computational requirements, but increases communication between ranks.
     - true, false
     - true
     - no
   * - TIMEPLOT_AUTOSCALING
     - If True, only provide log-scaled plots of training quantities over time if warranted by the data. If False, always produce all plots in linear, log, and loglog scales.
     - bool
     - True
     - yes
   * - USE_ENV_KERNELS
     - Override USE_CUSTOM_KERNELS for envsum, sensesum and featsum. To compute these sums using the indexmul kernel, select indexmul.
     - auto, true, false, pytorch, numba, cupy, triton, sparse, indexmul
     - auto
     - Not directly, use :func:`~hippynn.custom_kernels.set_custom_kernels`
   * - USE_INDEXMUL_KERNELS
     - Override USE_CUSTOM_KERNELS for indexmul, used in HIP-HOP-NN premix and when USE_ENV_KERNELS is set to indexmul.
     - auto, true, false, pytorch, sparse, numba, triton
     - auto
     - Not directly, use :func:`~hippynn.custom_kernels.set_custom_kernels`
   * - INTERACTION_SCHEDULE
     - Whether to multiply the features by the interaction weights before or after summing over neighbors in scalar HIP-NN and HIP-HOP-NN. See :doc:`/user_guide/ckernels`.
     - postmix, premix, heuristic, auto
     - postmix
     - Call :func:`~hippynn.custom_kernels.clear_caches` after changing this setting.
   * - TRITON_AUTOTUNE
     - How many configurations to try for the triton interaction kernels. See :doc:`/user_guide/ckernels`.
     - off, fast, moderate, full
     - fast
     - Call :func:`~hippynn.custom_kernels.clear_caches` after changing this setting.
   * - USE_TENSOR_ENV_KERNELS
     - Select the sum over neighbors in HIP-NN-TS and in the postmix calculation for HIP-HOP-NN. See :doc:`/user_guide/ckernels`.
     - auto, true, false, pytorch, envsum, triton, triton_indexmul
     - auto
     - Not directly, use :func:`~hippynn.custom_kernels.set_custom_kernels`
   * - USE_POLYNOMIAL_KERNELS
     - Override USE_CUSTOM_KERNELS for hop_invariants, the calculation of rotational invariants in HIP-HOP-NN.
     - auto, true, false, pytorch, numba, triton, triton_parallel, triton_codegen
     - auto
     - Not directly, use :func:`~hippynn.custom_kernels.set_custom_kernels`
