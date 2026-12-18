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
followed by ``"numba"``. ``"triton"`` comes with recent versions of ``"pytorch"``, so
optimistically you may already be configured to use the custom kernels.
On the CPU, we recommend ``"numba"``. If you can't install numba, you can also use the
sparse matrix operations in pytorch for the environment sums and indexmul.
See `The indexmul Kernel`_ below.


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
     - Recommended for CPU.
   * - cupy
     - CSR-dense hybrid with cupy/C code.
     - Yes
     - Great
     - no
     - yes
     - cupy, numba
     - Requires numba to import the cupy implementation.
   * - sparse
     - CSR-dense using torch.sparse operations.
     - Yes
     - Varies
     - Yes
     - Yes
     - pytorch
     - Select separately for the environment sums or indexmul.
   * - mps
     - CSR-dense with Metal shaders compiled by pytorch.
     - Yes
     - Great
     - no
     - Apple
     - pytorch
     - Indexmul and the polynomials. The environment sums use indexmul. No double precision.

.. note::
   For the ordinary environment sums, the triton implementation uses numba on the CPU
   if it is available, and pytorch otherwise. The cupy implementation uses numba on the CPU.

.. note::
   Custom Kernels do come with some launch overheads compared to the pytorch implementation.
   If your workload is small (small batch sizes, networks, and/or small systems)
   and you're using a GPU, then you may find best performance with kernels set to ``"pytorch"``.

.. note::
   ``USE_ENV_KERNELS = "sparse"`` does not handle repeated pairs of atoms, as can occur
   in small systems with periodic boundary conditions. To use sparse matrix multiplication
   in this case, set ``USE_ENV_KERNELS = "indexmul"`` and ``USE_INDEXMUL_KERNELS = "sparse"``.


Selecting Custom Kernels
------------------------

With the default setting of ``USE_CUSTOM_KERNELS = "auto"``, we choose an implementation
separately for each family of kernels. For the ordinary environment sums we try triton,
cupy, ``"mps_indexmul"``, numba and pytorch, in that order. ``"mps_indexmul"`` computes the
environment sums with the mps implementation of indexmul, since the numba kernels support only
the CPU and CUDA GPUs. If we can use triton for envsum but not for the
polynomials, we can still use numba for the polynomials. We don't need to time any
calculations to make this choice.

If you specify a package instead (``"triton"``, ``"numba"``, ``"cupy"``, ``"mps"`` or ``"pytorch"``),
it must be available. We use its recommended implementations, reverting to pytorch for
operations for which it doesn't provide one. For example, with ``USE_CUSTOM_KERNELS = "triton"``
we try ``"triton_codegen"`` for the polynomials, followed by ``"triton"`` and then ``"pytorch"``.

You can also select particular implementations using ``USE_ENV_KERNELS``, ``USE_TENSOR_ENV_KERNELS``,
``USE_INDEXMUL_KERNELS`` and ``USE_POLYNOMIAL_KERNELS``. These default to ``"auto"``, meaning
to follow the rule above. If you set ``USE_POLYNOMIAL_KERNELS = "triton"``,
we use that particular implementation even if ``"triton_codegen"`` is available. If you ask for
an implementation that is unavailable, we raise an error.

For example, to use the triton implementation of indexmul for the ordinary environment
sums, you could do the following::

    import hippynn

    hippynn.settings.USE_ENV_KERNELS = "indexmul"
    hippynn.settings.USE_INDEXMUL_KERNELS = "triton"
    hippynn.custom_kernels.set_custom_kernels("auto")

For HIP-NN-TS and the postmix calculation in HIP-HOP-NN, with automatic selection we try ``"triton_indexmul"``
first, then the fused tensor kernel (``"triton"``), then ``"mps_indexmul"`` and finally ``"pytorch"``.
``"triton_indexmul"`` and ``"mps_indexmul"`` use the triton and mps implementations of indexmul,
respectively, independently of ``USE_INDEXMUL_KERNELS``.
Set ``USE_TENSOR_ENV_KERNELS`` to ``"envsum"`` (or equivalently ``"pytorch"``) to use
the ordinary ``envsum`` selected by ``USE_ENV_KERNELS``.

Setting ``USE_CUSTOM_KERNELS`` to ``True`` is like using ``"auto"``, except that we raise
an error if there are no recommended implementations available from triton, numba or cupy.
For an individual family, ``True`` means to try all the recommendations for that family,
regardless of the global setting, but to raise an error rather than revert to ``"pytorch"``.
For example, sparse pytorch will suffice for indexmul. In either case ``False`` is equivalent
to ``"pytorch"``.

:func:`~hippynn.custom_kernels.set_custom_kernels` reads the individual kernel settings
when it is called. Its argument takes the place of ``USE_CUSTOM_KERNELS`` and defaults
to ``True``, not ``"auto"``. See :doc:`settings` for a list of the available options.


Autotuning the triton kernels
-----------------------------

The first time we use ``envsum``, ``tensor_envsum``, ``indexmul`` or their derivatives
for a given layer size, triton tries a few configurations and uses the fastest one.
This is the default (``TRITON_AUTOTUNE = "fast"``). We group the numbers of atoms
or pairs by factors of 16 so we can tune separately for small and large batches.

We narrow down the list of configurations for each kernel based on the layer size,
floating point type and GPU. To reduce the start-up time, set ``TRITON_AUTOTUNE = "off"``.
We then choose one configuration without timing it, but still have to compile the kernel.
To try more configurations, use ``"moderate"`` or ``"full"``. The latter can take several
minutes. This setting is independent of ``INTERACTION_SCHEDULE``.

Triton reuses the choice made on the first GPU for a given problem size. If you
change ``TRITON_AUTOTUNE`` or switch to a different type of GPU, call
``hippynn.custom_kernels.clear_caches()`` to choose again. This also clears the
sorted pairs, interaction schedules and cached polynomials, but leaves compiled
kernels and timings on disk.

.. note::
   Before capturing a CUDA graph, run the calculation once with the same input shapes
   and data types, including any derivatives you want to capture. Both autotuning and
   preparing the polynomial tables can require synchronization, which CUDA does not
   allow during graph capture. Repeat the warmup if you clear the caches.


Detailed Explanation
--------------------
Analogs of convolutional layers that apply to continuously variable points in space, such as the
HIP-NN interaction layer, can be awkward to write in pure pytorch.

The :mod:`~hippynn.custom_kernels` subpackage implements some more efficient kernels for both the forward
and backward pass of the sum over neighbors. This is implemented, more or less, as a CSR-type
sparse sum over the set of pairs of atoms, which, depending on the kernel, utilizes some
mixture of inner products and outer products on the remaining "feature" and "sensitivity" axes.
To use dense pytorch operations instead, set ``USE_CUSTOM_KERNELS = "pytorch"`` and leave
the individual kernel settings at ``"auto"``.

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
a small number of elements, because the memory waste in a pure pytorch
implementation is proportional to the number of input features.
Nonetheless, for most purposes we recommend leaving the custom kernels on.
If you suspect problems with the installation of ``numba`` or ``cupy``, it can be
useful to compare the results with pytorch.

The three environment kernels correspond to the interaction sum in HIP-NN.
For a pair :math:`p`, let :math:`p_i` and :math:`p_j` denote the first and second atoms
of the pair, respectively. We can write the interaction sum as follows:

.. math::

    a'_{i,a} = \sum_{\nu,b} V^\nu_{a,b} e^{\nu}_{i,b}

    e^{\nu}_{i,b} = \sum_{p:p_i=i} s^\nu_{p} z_{p_j,b}

Here :math:`z` are the input features, :math:`s` are the sensitivities and :math:`V` are the
interaction weights. The contribution to the pre-activation from the neighbors of atom
:math:`i` is :math:`a'_{i,a}`. The intermediate quantity :math:`e` is referred to as the environment.

We use ``envsum`` to compute :math:`e`. In the backwards pass, let :math:`g^\nu_{i,b}`
be the derivative of the loss :math:`L` with respect to :math:`e^\nu_{i,b}`.
We use ``sensesum`` and ``featsum``, respectively, to compute

.. math::

    \frac{\partial L}{\partial s^\nu_p} = \sum_b g^\nu_{p_i,b} z_{p_j,b}

    \frac{\partial L}{\partial z_{j,b}} = \sum_{p:p_j=j}\sum_\nu g^\nu_{p_i,b} s^\nu_p.

These three functions form a closed system under automatic differentiation. For example,
in the backwards pass for ``sensesum`` we need ``envsum`` and ``featsum``. We register the
three sums together as pytorch custom operators, so we can use the same kernels in the
backwards pass and again in the double-backwards pass when training to forces.

For pytorch we try ``"pytorch_compile"`` first, then ``"pytorch_raw"``. Both use the
same differentiation rules. In ``"pytorch_compile"`` we use ``torch.compile`` on the
three sums individually, not on their differentiation rules. We only register this
implementation if pytorch reports that it supports Inductor and we can set up ``torch.compile``.

This check doesn't test your C++ compiler. PyTorch does the actual compilation when you
call each sum, so compiler errors at that point still propagate. For example, if your
compiler doesn't support C++20, set ``USE_ENV_KERNELS = "pytorch_raw"`` to use the
uncompiled sums.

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

With ``"triton_indexmul"``, :func:`~hippynn.custom_kernels.tensor_envsum` takes the outer product
of :math:`T` with :math:`s` for each pair and uses indexmul to sum over neighbors. We can also use this
product in place of the sensitivities in :func:`~hippynn.custom_kernels.envsum`. In either
case we have to store :math:`N_\mathrm{tensor}` times as many sensitivities for each pair of atoms.

The dedicated triton tensor kernel computes the outer product inside the loop over neighbors,
so that we don't have to store it for all of the pairs. As with envsum, we can use the
same products and sums, with different indices summed over, to compute the derivatives
with respect to the pair tensors, sensitivities and features. We compute the contributions
from each pair to whichever derivatives we need in a single call to the triton kernel.
For the features we still have to add these contributions onto the second atom of each pair.
On the CPU we revert to the pytorch implementation of tensor_envsum, which can still use
a custom kernel for envsum.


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
store the tensor environment. For scalar HIP-NN, we omit :math:`T` and use ``featsum``
with the pair indices interchanged to accumulate :math:`m` directly onto the first atom
of each pair. In this case, the sum over neighbors involves the *output* features instead
of the *input* features. This can be considerably more work, for example in the first
interaction layer of a network with very few elements.

We refer to these two orders of summation as ``"postmix"`` and ``"premix"``, respectively.
You can select either one using ``INTERACTION_SCHEDULE``. The default is ``"auto"``.
Changing the order does not change the network or its parameters, although there can be
differences due to roundoff. This setting applies to scalar HIP-NN and HIP-HOP-NN, but not
to the vector and quadrupole interaction layers of HIP-NN-TS or to the calculation of invariants.

If you would rather not choose the order yourself, there are two other options:

* ``"heuristic"`` estimates the number of multiplications and additions in the forward pass
  and uses the order requiring fewer of them. If the estimates are equal, we use ``"postmix"``.
* ``"auto"`` uses the same estimate if one order requires more than ten times as much work
  as the other. Otherwise, we run both calculations once to allow for compilation, then time
  three forward passes of each and use the one with the shorter median time.

We save the chosen order for subsequent batches with similar numbers of atoms and neighbors,
for the same layer dimensions, device and floating point type. To choose again, e.g. after
changing ``INTERACTION_SCHEDULE``, call ``hippynn.custom_kernels.clear_caches()``.

With ``"auto"``, if one order runs out of memory during timing, we issue a warning and
select the other. We do not switch orders if the forward pass itself fails.

Both options use ``"postmix"`` if there are no pairs. Neither takes the time for the backwards
pass into account. With ``"heuristic"`` we only run one of the two calculations, but there
may still be some start-up time associated with compilation and autotuning of the kernels.

If you use ``torch.compile`` with ``fullgraph=True``, we recommend setting
``INTERACTION_SCHEDULE`` to ``"postmix"`` or ``"premix"``. With ``"auto"`` we may have to
time both orders if we haven't already chosen one, and pytorch can't trace the timings.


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
written in terms of the same operation. For the derivatives of ``angsum`` we gather
the gradient of the tensor features at :math:`p_i` and take an inner product with a quantity
specified for each pair, either :math:`m` or :math:`T`. We call this operation ``angdot``.

We use indexmul for ``mixmsg`` and ``angsum`` in HIP-HOP-NN. You can also use it for
``envsum``, ``sensesum`` and ``featsum`` by setting ``USE_ENV_KERNELS`` to ``"indexmul"``.
With automatic selection we try triton, mps, numba, sparse and finally dense pytorch.
For CPU tensors the triton and mps implementations try numba, sparse and dense pytorch, in
that order. For GPU tensors the numba implementation uses sparse pytorch if available,
and dense pytorch otherwise.

On Apple GPUs, ``"mps"`` uses Metal shaders compiled at import time by ``torch.mps.compile_shader``,
so no other package is needed. As in the triton implementation, we divide each row of the result among
the threads, so that only one thread writes each element and we don't need atomic adds. The lanes of each
SIMD group share the lookups of the pairs. Depending on the layout of the inputs, each thread computes
several elements of the result, or several lanes share the sum for one element. Metal has no double
precision. We support single and half precision and bfloat16, accumulating in single precision.

With ``"sparse"`` we use sparse matrix multiplication in pytorch so we don't need to
store the products for all pairs before summing. For small systems it can take longer
to set up the sparse matrix than to do the sum directly. Set ``USE_INDEXMUL_KERNELS``
to ``"pytorch"`` to use the dense implementation instead.

To compare the speed of the indexmul implementations in each of these operations, including
the derivatives of ``mixmsg`` and ``angsum``, run for example::

    python -m hippynn.custom_kernels.indexed_bilinear.test_speed_indexmul --all-cpu --accelerator cpu --medium 10

The options are the same as for ``hippynn.custom_kernels.env.test_speed_env``.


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
and their derivatives. To clear these tables and the triton and Metal evaluators built from them, call
``hippynn.custom_kernels.clear_caches()``.

If you use ``torch.compile`` with ``fullgraph=True``, run the calculation once without
compilation so we can construct the polynomials before pytorch traces the calculation.
If you clear the caches, repeat this step and recompile, since the compiled calculation
may refer to the old polynomials.

On the CPU we use numba. On NVIDIA and AMD GPUs there are three options for ``USE_POLYNOMIAL_KERNELS``:

* ``"triton"`` computes all the invariants for a group of tensor features in one triton program.
* ``"triton_parallel"`` uses a separate program for each polynomial in the group. This gives
  us more parallelism if there are very few atoms or features.
* ``"triton_codegen"`` generates the code to evaluate the polynomials, rather than looking up
  the coefficients and indices during the calculation. We generate a new kernel the first time
  each order of derivative is needed, but not for different batch sizes or strides of the input.
  Compilation can take a few seconds for the orders used in HIP-HOP-NN.
  This option requires triton's experimental Gluon package and an NVIDIA GPU.
  With automatic selection we use this implementation whenever it is available.

The first two implementations use ``tl.gather``, which requires ``triton>=3.3``.

On Apple GPUs, ``"mps"`` generates the same code as ``"triton_codegen"``, this time in the
Metal shading language, and compiles it with ``torch.mps.compile_shader``. Metal compiles
even the double-backwards pass in a fraction of a second. Metal has no double precision,
so this implementation supports single and half precision and bfloat16, computing in single
precision. For other types we use pytorch.

All of these implementations revert to numba on the CPU if it is available, and otherwise to pytorch. For
``l_max <= 1`` there are so few invariants that it is faster to use pytorch directly.
The numba, triton and mps implementations share this cutoff (see
``hippynn.custom_kernels.polynomials.PYTORCH_L_MAX``).

To compare the speed with pytorch for each value of ``l_max``, with ``n_max=4``, run::

    python -m hippynn.custom_kernels.polynomials.test_speed_polynomials
