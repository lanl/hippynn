Custom Kernels
==============

Bottom line up front
--------------------

If possible, install ``triton`` and ``numba``, as they will accelerate HIP-NN networks
and reduce memory cost on GPU and CPU, respectively.


Brief Description
-----------------

We use custom kernels in hippynn to accelerate the HIP-NN neural network message passing and
to significantly reduce the amount of memory required in passing messages.
On the GPU, the best implementation to select is ``"triton"``, followed by ``"cupy"``,
followed by ``"numba"``. On the CPU, only ``"numba"`` is available. In general, these
custom kernels are very useful, and the only reasons for them to be off is if are
if the packages are not available for installation in your environment or if diagnosing
whether or not a bug could be related to potential misconfiguration of these additional packages.
``"triton"`` comes with recent versions of ``"pytorch"``, so optimistically you may already be
configured to use the custom kernels. Finally, there is the ``"sparse"`` implementation, which
uses torch.sparse functions. This saves memory much as the kernels from external packages,
however, it does not currently achieve a significant speedup over pytorch.


Comparison Table
----------------


.. list-table:: Hippynn Custom Kernels Options Summary
   :widths: 4 30 3 3 3 3 10 30
   :header-rows: 1

   * - Name
     - Description
     - Low memory
     - Speedup
     - CPU
     - GPU
     - Required Packages
     - Notes
   * - pytorch
     - Dense operations and index add operations
     - No
     - No
     - Yes
     - Yes
     - None
     - lowest overhead, gauranteed to run, but poorest performance
       for large data
   * - triton
     - CSR-dense with OpenAI's triton compiler
       using autotuning.
     - Yes
     - Excellent
     - no
     - yes
     - triton
     - Best option for GPU. Does incur some start-up lag due to autotuning.
   * - numba
     - CSR-dense hybrid with numba
     - Yes
     - Good
     - Yes
     - Yes
     - numba
     - Best option for CPU; non-CPU implementations fall back to this on CPU when available.
   * - cupy
     - CSR-dense hybrid with cupy/C code.
     - Yes
     - Great
     - no
     - yes
     - cupy
     - Direct translation of numba algorithm, but has improved performance.
   * - sparse
     - CSR-dense using torch.sparse operations.
     - Yes
     - None
     - Yes
     - Yes
     - pytorch>=2.4
     - Cannot handle all systems, but raises an error on failure.

.. note::
   Kernels which do not support the CPU fall back to numba if it is available, and
   to pytorch if it is not.

.. note::
   Custom Kernels do come with some launch overheads compared to the pytorch implementation.
   If your workload is small (small batch sizes, networks, and/or small systems)
   and you're using a GPU, then you may find best performance with kernels set to ``"pytorch"``.

.. note::
   The sparse implementation is slow for very small workload sizes. At large workload
   sizes, it is about as fast as pytorch (while using less memory), but still slower
   than numba.

.. note::
   The sparse implementation does not handle message-passing where atoms can appear
   together in two or more sets of pairs due to small systems with periodic boundary conditions.


For information on how to set the custom kernels, see :doc:`settings`


Detailed Explanation
--------------------
Analogs of convolutional layers that apply to continously variable points in space, such as the
HIP-NN interaction layer, can be awkward to write in pure-pytorch.

The :mod:`~hippynn.custom_kernels` subpackage implements some more efficient kernels for both the forward
and backward pass of the sum over neighbors. This is implemented, more or less, as a CSR-type
sparse sum over the set of pairs of atoms, which, depending on the kernel, utilizes some
mixture of inner products and outer products on the remaining "feature" and "sensitivity" axes.
This behavior can be switched off (and is off by default if the dependencies are not installed)
to revert to a pure pytorch implementation.

The custom kernels provide *much* better memory footprint than the pure pytorch implementation,
and a very good amount of speedup on those core operations. The memory footprint of the pytorch
implementation is approximately:

.. math::

    O(N_\mathrm{pairs}N_\mathrm{sensitivities}N_\mathrm{features}),

whereas the memory footprint of the custom kernels is approximately

.. math::

    O(N_\mathrm{pairs}N_\mathrm{sensitivities} +
      N_\mathrm{atoms}N_\mathrm{features}N_\mathrm{sensitivities}).

The custom kernels are implemented using ``triton``, ``cupy`` and/or ``numba``, depending
on what is installed in your python environment.
However, there are certain overheads in using them.
In particular, if you are using a GPU and your batch size is small,
the pytorch implementations may actually be faster, because they launch more quickly.
This is especially true if you use a shallow HIP-NN type model (one interaction layer) with
with a small number of elements, because the memory waste in a pure pytorch
implementation is proportional to the number of input features.
Nonetheless for most practical purposes, keeping custom kernels
on at all times is computationally recommended.
If you are using a CPU, the custom kernels are provided only using ``numba``, but they
do not come with any large overheads, and so provide computatonal benefits at all times.
The only reason to turn custom kernels off, in general, is to diagnose whether there are
issues with how they are being deployed; if ``numba`` or ``cupy`` is not correctly installed,
then we have found that sometimes the kernels may silently fail.

The three custom kernels correspond to the interaction sum in hip-nn:

.. math::

    a'_{i,a} = \sum_{\nu,b} V^\nu_{a,b} e^{\nu}_{i,b}

    e^{\nu}_{i,a} = \sum_p s^\nu_{p} z_{p_j,a}

Where :math:`a` is the pre-activation for an interaction layer using input features :math:`z`.

For envsum, sensesum, featsum:

.. math::

    e^{\nu}_{i,a} = \sum_p s^\nu_{p} z_{p_j,a}

    s_{p,\nu} = \sum_{a} e^{\nu}_{p_i,a} z_{p_j,a}

    f_{j,a} = \sum_{\nu,i} e_{p_i,\nu,a} s_{p_i,a}

These three functions form a closed system under automatic differentiation, and are linked to each
other in pytorch's autograd, thereby supporting custom kernels in backwards passes and in
double-backwards passes associated with Force training or similar features.

Custom kernels can be set ahead of time using :doc:`/user_guide/settings` and dynamically
using :func:`~hippynn.custom_kernels.set_custom_kernels`.
``USE_CUSTOM_KERNELS`` selects the implementation of all kernel families; each family also has its own setting
(``USE_ENV_KERNELS``, ``USE_TENSOR_ENV_KERNELS``, ``USE_INDEXMUL_KERNELS``, ``USE_POLYNOMIAL_KERNELS``) which overrides it.
These default to ``auto``, which inherits the implementation selected by ``USE_CUSTOM_KERNELS``.
The family settings are read when :func:`~hippynn.custom_kernels.set_custom_kernels` is called.


Interaction schedules and indexed contractions
----------------------------------------------

Scalar HIP-NN and HIP-HOP-NN can apply the learned interaction weights before or after summing
neighbor contributions. ``INTERACTION_SCHEDULE`` controls this order independently of the kernel family settings:

* ``postmix`` (default) computes :func:`~hippynn.custom_kernels.envsum` or
  :func:`~hippynn.custom_kernels.tensor_envsum`, then applies the weights by matrix multiplication.
* ``premix`` applies the weights to the atom features first. It contracts the result with the radial
  sensitivities and sums the messages with the angular components. For scalar interactions a single
  contraction sums directly onto atoms. This avoids the full tensor environment but can be more
  expensive when the input feature dimension is small.
* ``heuristic`` chooses the schedule with fewer estimated forward multiply-adds, using ``postmix``
  on ties or when there are no pairs. It runs only the chosen schedule. Individual kernels may
  still compile and autotune.
* ``auto`` compares the same counts and, when they are within a factor of ten, times the two
  warmed-up forwards. The timed choice is cached per device, dtype, active kernels and shape,
  grouping similar atom and neighbor counts. The first call can include compilation of both schedules.

Neither selection method accounts for backward time. Different orders may round differently.

The premix contractions use :func:`~hippynn.custom_kernels.indexmul`, which multiplies rows selected by
pair indices and optionally sums them into output rows. Both adjoints are the same contraction with
permuted operands and indices. ``USE_INDEXMUL_KERNELS`` selects ``pytorch``, ``numba`` (CPU) or
``triton`` (GPU, with CPU fallback). For example, to use automatic scheduling and the tiled GPU kernels::

    import hippynn

    hippynn.settings.INTERACTION_SCHEDULE = "auto"
    hippynn.custom_kernels.set_custom_kernels("triton")

To use indexmul for the existing environment operations as well, set ``USE_ENV_KERNELS="indexmul"``
before calling ``set_custom_kernels``. With ``USE_TENSOR_ENV_KERNELS="pytorch"`` the tensor environment
also uses the selected envsum. With ``USE_TENSOR_ENV_KERNELS="triton"`` it uses the fused kernel on GPU.
The schedule does not change the vector or quadrupole layers, or polynomial evaluation.


Tensor message passing and polynomial invariants
------------------------------------------------

HIP-NN-TS and HIP-HOP-NN use two further families of kernels, which follow the active implementation:
if the implementation set by :func:`~hippynn.custom_kernels.set_custom_kernels` provides them, they are used,
and otherwise the pytorch versions are used, unless their settings override this. Currently ``"triton"`` provides both,
and ``"numba"`` provides :func:`~hippynn.custom_kernels.hop_invariants`. On CPU tensors the triton versions fall back to
the numba version of :func:`~hippynn.custom_kernels.hop_invariants` if it is available, and otherwise to the pytorch versions.

:func:`~hippynn.custom_kernels.tensor_envsum` is the envsum of the outer product of
pair tensors :math:`T` (such as the unit vectors :math:`\hat{r}_p`) and sensitivities:

.. math::

    e^{t,\nu}_{i,a} = \sum_p T^t_{p} s^\nu_{p} z_{p_j,a}

The pytorch version forms the sensitivities :math:`T^t_{p} s^\nu_{p}` and calls the active envsum.
The triton version fuses the product into the sum, so these are never stored.
Each of its gradients is a product of all operands but one, which the same kernel computes,
so it is differentiable to any order. Its setting is ``USE_TENSOR_ENV_KERNELS``.

:func:`~hippynn.custom_kernels.hop_invariants` computes the HIP-HOP-NN invariants of the tensor features.
The pytorch version is :func:`~hippynn.custom_kernels.polynomials.polynomials_pytorch.calc_invariants`.
The triton version represents each invariant as a polynomial in the components of the tensor features,
and evaluates all of them in one kernel. The derivative of a polynomial is again a polynomial,
so this is also differentiable to any order. It requires ``triton>=3.3``.
``USE_POLYNOMIAL_KERNELS="triton_parallel"`` selects a variant whose kernel evaluates each polynomial in a separate program,
which gives more parallelism when there are few tensor features.
On NVIDIA GPUs with Triton's experimental Gluon package, ``USE_POLYNOMIAL_KERNELS="triton_codegen"``
generates a straight-line kernel for each polynomial table, including each derivative order on first use.
The same kernel handles different batch sizes and input strides.
The numba version evaluates the same polynomials on CPU.
Its setting is ``USE_POLYNOMIAL_KERNELS``.
For ``l_max<=1`` there are few invariants and the pytorch version is faster, so both use it instead
(see ``PYTORCH_L_MAX`` in :mod:`~hippynn.custom_kernels.polynomials.polynomials_triton`
and :mod:`~hippynn.custom_kernels.polynomials.polynomials_numba`).
The speed of these versions can be compared with the pytorch version, using the invariants of ``n_max=4`` at each ``l_max``,
by running ``python -m hippynn.custom_kernels.polynomials.test_speed_polynomials``.
