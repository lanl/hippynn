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

The three environment kernels correspond to the interaction sum in HIP-NN.
For a pair :math:`p`, let :math:`p_i` and :math:`p_j` denote the first and second atoms
of the pair, respectively. We can write the interaction sum as follows:

.. math::

    a'_{i,a} = \sum_{\nu,b} V^\nu_{a,b} e^{\nu}_{i,b}

    e^{\nu}_{i,b} = \sum_{p:p_i=i} s^\nu_{p} z_{p_j,b}

Here :math:`z` are the input features, :math:`s` are the sensitivities and :math:`V` are the
interaction weights. The contribution to the pre-activation from the neighbors of atom
:math:`i` is :math:`a'_{i,a}`. The intermediate quantity :math:`e` is referred to as the environment.

For envsum, sensesum and featsum, respectively, we have:

.. math::

    e^{\nu}_{i,a} = \sum_{p:p_i=i} s^\nu_{p} z_{p_j,a}

    s^\nu_{p} = \sum_{a} e^{\nu}_{p_i,a} z_{p_j,a}

    f_{j,a} = \sum_{p:p_j=j}\sum_\nu e^\nu_{p_i,a} s^\nu_p

These three functions form a closed system under automatic differentiation, and are linked to each
other in pytorch's autograd, thereby supporting custom kernels in backwards passes and in
double-backwards passes associated with Force training or similar features.

For the ``"pytorch"`` implementation we use ``torch.compile`` on the three sums individually,
not on their differentiation rules. We do this the first time we need each sum. If compilation
fails but the uncompiled calculation succeeds, we issue a warning and use the uncompiled
version of that sum on that device for subsequent calls.

Custom kernels can be set ahead of time using :doc:`/user_guide/settings` and dynamically
using :func:`~hippynn.custom_kernels.set_custom_kernels`.


Tensor Message Passing
----------------------

In HIP-NN-TS and HIP-HOP-NN, we also have a tensor associated with each pair of atoms.
For example, for the vector interaction, this is just the unit vector :math:`\hat{r}_p`
pointing along the line joining the two atoms. If we denote the components of the tensor
by :math:`T^t_p`, the sum over neighbors becomes

.. math::

    e^{t,\nu}_{i,a} = \sum_{p:p_i=i} T^t_p s^\nu_p z_{p_j,a}.

One way to accomplish this is to take the outer product of :math:`T` and :math:`s` for each
pair, and use the result in place of the sensitivities in :func:`~hippynn.custom_kernels.envsum`.
This is what the pytorch implementation of :func:`~hippynn.custom_kernels.tensor_envsum` does.
The disadvantage is that we now have to store :math:`N_\mathrm{tensor}` times as many
sensitivities for each pair of atoms.

The triton implementation computes the outer product inside the loop over neighbors,
so that we don't have to store it for all of the pairs. As with envsum, we can use the
same products and sums, with different indices summed over, to compute the derivatives
with respect to the pair tensors, sensitivities and features. On the CPU we revert to
the pytorch implementation of tensor_envsum, which can still use a custom kernel for envsum.


Order of the Interaction Sum
----------------------------

In writing the interaction sum above, we first summed over the neighbors of each atom
and then multiplied the environment by the interaction weights. We could just as well
have multiplied the features of each atom by the weights *before* summing over its neighbors.
For example, in the case of HIP-HOP-NN we have

.. math::

    q^\nu_{j,a} = \sum_b V^\nu_{a,b} z_{j,b}

    m_{p,a} = \sum_\nu s^\nu_p q^\nu_{p_j,a}

    a'_{i,t,a} = \sum_{p:p_i=i} T^t_p m_{p,a}.

Notice that the matrix multiplication involving :math:`V` now needs to be done only once
per atom, rather than once per atom for each tensor component. Also, we no longer have to
store the tensor environment. For scalar HIP-NN, we simply omit :math:`T` and accumulate
:math:`m` directly onto the first atom of each pair. In this case, the sum over neighbors
involves the *output* features instead of the *input* features. This can be considerably
more work, for example in the first interaction layer of a network with very few elements.

We refer to these two orders of summation as ``"postmix"`` and ``"premix"``, respectively.
You can select either one using ``INTERACTION_SCHEDULE``. The default is ``"postmix"``.
Changing the order does not change the network or its parameters, although there can be
differences due to roundoff. This setting applies to scalar HIP-NN and HIP-HOP-NN, but not
to the vector and quadrupole interaction layers of HIP-NN-TS or to the calculation of invariants.

If you would rather not choose the order yourself, there are two other options:

* ``"heuristic"`` estimates the number of multiplications and additions in the forward pass
  and uses the order requiring fewer of them. If the estimates are equal, we use ``"postmix"``.
* ``"auto"`` uses the same estimate if one order requires more than ten times as much work
  as the other. Otherwise, we run both calculations once to allow for compilation, then time
  three forward passes of each and use the one with the shorter median time. We save this
  choice for subsequent batches with similar numbers of atoms and neighbors, for the same
  layer dimensions, device, floating point type and kernel implementations.
  To repeat the timings, call ``hippynn.custom_kernels.clear_schedule_cache()``.

With ``"auto"``, if one order fails during timing or during the forward pass, we try the
other. For example, there might not be enough memory to store the tensor environment in
``"postmix"``. If the other order works, we issue a warning with the original error message.
If neither works, we raise both errors together in an ``ExceptionGroup``.

Both options use ``"postmix"`` if there are no pairs. Neither takes the time for the backwards
pass into account. With ``"heuristic"`` we only run one of the two calculations, but there
may still be some start-up time associated with compilation and autotuning of the kernels.


The indexmul Kernel
-------------------

Consider the last two sums in the premix calculation above. In the first, ``mixmsg``, we
take an inner product over sensitivities, much as we do in featsum. In the second, ``angsum``,
we take an outer product for each pair and accumulate the result onto the first atom, as in envsum.
The difference is that :math:`m` is already specified for each *pair*, whereas the features
in envsum are specified for each *atom*.

We can do all of these operations with one kernel, :func:`~hippynn.custom_kernels.indexmul`.
For each pair, we specify which rows of the two inputs to multiply, and which row of the
output to add the result to. For example, to compute envsum, we use the sensitivities of
pair :math:`p`, the features of atom :math:`p_j`, and add the outer product to the environment
of atom :math:`p_i`. To compute sensesum, we use the environment of atom :math:`p_i` and
the features of atom :math:`p_j`, and store their inner product over features for pair :math:`p`.
As with the three environment kernels, the backwards and double-backwards passes can be
written in terms of the same operation.

The premix calculation uses indexmul. You can also use it for envsum, sensesum and featsum
by setting ``USE_ENV_KERNELS`` to ``"indexmul"``. There are pytorch, numba (CPU) and triton
(GPU) implementations of indexmul. The numba implementation reverts to pytorch on the GPU,
and the triton implementation uses numba on the CPU if available, and otherwise pytorch.


Polynomial Invariants
---------------------

In HIP-HOP-NN we use :func:`~hippynn.custom_kernels.hop_invariants` to compute rotationally
invariant quantities from the tensor features. For example, if one of the features is a
vector :math:`v`, one such quantity is

.. math::

    v \cdot v = v_x^2 + v_y^2 + v_z^2.

On the left we have an inner product, and on the right we have a polynomial in the components
of :math:`v`. The same is true of the more complicated sums over tensor indices used in
HIP-HOP-NN. The pytorch implementation, :func:`~hippynn.custom_kernels.polynomials.polynomials_pytorch.calc_invariants`,
performs these sums directly. For the custom kernels we work out the coefficients of the
polynomials once, and then evaluate the same polynomials for every feature of every atom.

There is a further convenience in writing the invariants this way. If the invariants are
:math:`P_j(x)`, and :math:`g_j` is the derivative of the loss with respect to :math:`P_j`,
then in the backwards pass we need to compute

.. math::

    \frac{\partial L}{\partial x_i} = \sum_j g_j \frac{\partial P_j}{\partial x_i}.

This is itself a polynomial in :math:`x` and :math:`g`, so we can use the same kernel for
the backwards pass, and again for the double-backwards pass when training to forces.

For higher orders it can be much cheaper to work out some of the sums over tensor indices
before expanding the polynomials. For example, in Eq. (9) of
`Bolton et al. <https://arxiv.org/abs/2611.21308v1>`_ we need the same sum three times:

.. math::

    U_{xyz} = \sum_{ij} T^{(3)}_{xij} T^{(4)}_{ijyz}.

We can evaluate the 15 independent components of :math:`U` with one set of polynomials,
then use those components along with the original features in a second set. We can also
reuse :math:`U` in a fourth-degree invariant, :math:`\sum_{xyz} U_{xyz}^2`. In the numba
and table-based triton implementations this costs an extra kernel and we have to store
:math:`U` for every feature of every atom. We therefore look for at least three
non-overlapping uses in a single invariant before adding this step.

With ``"triton_codegen"`` each thread computes the intermediate components it needs
as local variables. Now even two uses can be worthwhile. We count how many monomials
we save across the invariants, subtracting the number needed to compute the intermediate
once. We choose the pair of tensors with the largest positive saving and repeat for the
remaining invariants, allowing up to 32 intermediate components in total.

In the backwards pass we first collect all the contributions to :math:`\partial L/\partial U_{xyz}`
and use this as another local variable wherever we need it. This way we still need only
one polynomial kernel per pass. By the double-backwards pass there can be four local
variables for each original intermediate component. We use the same limit in single
and double precision to balance the arithmetic saved against the extra registers needed.

The higher-order contractions are available to the polynomial kernels given the
corresponding tensor features and Cartesian bases; this does not extend the orders
accepted by the network layers.

Since we use the same Cartesian basis throughout HIP-HOP-NN, layers with the same ``l_max``
and ``n_max`` on the same device and with the same floating point type share the polynomials
and their derivatives. To clear these tables and the triton evaluators built from them, call
``hippynn.custom_kernels.clear_polynomial_cache()``.

On the CPU we use numba. On the GPU there are three options for ``USE_POLYNOMIAL_KERNELS``:

* ``"triton"`` computes all the invariants for a group of tensor features in one triton program.
* ``"triton_parallel"`` uses a separate program for each polynomial in the group. This gives
  us more parallelism if there are very few atoms or features.
* ``"triton_codegen"`` generates the code to evaluate the polynomials, rather than looking up
  the coefficients and indices during the calculation. We generate a new kernel the first time
  each order of derivative is needed, but not for different batch sizes or strides of the input.
  This option requires triton's experimental Gluon package and an NVIDIA GPU.

The first two implementations use ``tl.gather``, which requires ``triton>=3.3``.
All three revert to numba on the CPU if it is available, and otherwise to pytorch. For
``l_max <= 1`` there are so few invariants that it is faster to use pytorch directly.
Both the numba and triton implementations do this (see ``PYTORCH_L_MAX`` in each module).

To compare the speed with pytorch for each value of ``l_max``, with ``n_max=4``, run::

    python -m hippynn.custom_kernels.polynomials.test_speed_polynomials


Selecting Custom Kernels
------------------------

With the default setting of ``USE_CUSTOM_KERNELS = "auto"``, we use the first available
recommendation for each family of kernels. For example, if we can use triton for envsum but
not for the polynomials, we can still use numba for the polynomials. We don't need to time
any calculations to make this choice.

If you specify a package instead, we use the recommended implementations from that package
only, reverting to pytorch for operations for which none are available. For example, with
``USE_CUSTOM_KERNELS = "triton"`` we try ``"triton_codegen"`` for the polynomials, followed by
``"triton"`` and then ``"pytorch"``.

You can also select particular implementations using ``USE_ENV_KERNELS``, ``USE_TENSOR_ENV_KERNELS``,
``USE_INDEXMUL_KERNELS`` and ``USE_POLYNOMIAL_KERNELS``. The default for each of these is
``"auto"``, meaning to follow the rule above. If you set ``USE_POLYNOMIAL_KERNELS = "triton"``,
we use that particular implementation even if ``"triton_codegen"`` is available. If you ask for
an implementation that is unavailable, we raise an error.

For example, to have hippynn choose the order of the interaction sum, and use the triton
implementation of indexmul even for the ordinary environment sums, you could do the following::

    import hippynn

    hippynn.settings.INTERACTION_SCHEDULE = "auto"
    hippynn.settings.USE_ENV_KERNELS = "indexmul"
    hippynn.custom_kernels.set_custom_kernels("triton")

For HIP-HOP-NN this still allows the triton implementation of ``tensor_envsum`` in
postmix. To use indexmul for both orders, also set ``USE_TENSOR_ENV_KERNELS = "pytorch"``
before calling :func:`~hippynn.custom_kernels.set_custom_kernels`. The pytorch implementation
forms the outer product of the tensor components and sensitivities and calls ``envsum``,
which we have selected to use indexmul.

Note that :func:`~hippynn.custom_kernels.set_custom_kernels` reads the individual kernel
settings when it is called, whereas you can change ``INTERACTION_SCHEDULE`` and
``TRITON_AUTOTUNE`` directly between calls to the interaction layer. See :doc:`settings`
for a list of the available options.


Autotuning the triton kernels
-----------------------------

Once we have chosen a kernel, we still have to decide how much work to give each
triton program. For example, in ``envsum`` we can compute all the features for a
few sensitivities at a time, or work on fewer features and more sensitivities.
We can time several such choices the first time we encounter a new layer size.
The backwards pass may need different timings from the forward pass.

``TRITON_AUTOTUNE`` controls how many configurations we try for ``indexmul``,
``envsum``, ``tensor_envsum`` and their derivatives:

* ``"off"`` uses a single configuration chosen from the sizes and layout of the inputs.
* ``"fast"`` (default) tries a short list of configurations that worked well in our tests.
* ``"moderate"`` tries more block sizes and numbers of warps. On GPUs with 64 threads
  per warp, we can try larger blocks. When there are few atoms or pairs relative to
  the number of multiprocessors, we also try smaller blocks to give the GPU more
  work to do in parallel.
* ``"full"`` also varies parameters such as the number of pipeline stages over a wide
  range of block sizes. This can take many minutes even for a single network.

We reuse the choice for similar inputs on the same device at the same tuning level.
Recent versions of triton can also save the timings to disk for use in later runs.
Even with ``TRITON_AUTOTUNE = "off"``, triton still has to compile the kernels, and
``INTERACTION_SCHEDULE = "auto"`` can still time the two orders of summation.
To avoid both sets of timings you can, for example, leave ``INTERACTION_SCHEDULE``
at its default of ``"postmix"`` and set ``hippynn.settings.TRITON_AUTOTUNE = "off"``.
