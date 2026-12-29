Custom Kernels
==============

Bottom line up front
--------------------

If you can, install ``triton`` and ``numba``. They make HIP-NN networks faster and save memory,
on the GPU and the CPU respectively. hippynn finds them by itself, so usually there's
nothing else you need to do.


Brief Description
-----------------

Most of the time and memory in a HIP-NN type network goes into passing messages between
neighboring atoms. Custom kernels are faster versions of those sums, and they need much less memory.

On the GPU, the best choice is ``"triton"``, followed by ``"cupy"`` and then ``"numba"``. Recent versions
of pytorch come with ``"triton"``, so you may already be using it. On the CPU, we recommend ``"numba"``.
If you can't install it, the sparse matrix operations in pytorch also save memory, see
`The indexmul Kernel`_ below. On Apple GPUs, ``"mps"`` works without any other package.

To see what you have, and what you're using::

    import hippynn

    print(hippynn.custom_kernels.CUSTOM_KERNELS_AVAILABLE)
    print(hippynn.custom_kernels.CUSTOM_KERNELS_ACTIVE)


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
     - lowest overhead, guaranteed to run, but poorest performance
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
     - You select it separately, for the environment sums or for indexmul.
   * - mps
     - CSR-dense with Metal shaders compiled by pytorch.
     - Yes
     - Great
     - no
     - Apple
     - pytorch
     - Indexmul and the polynomials. The environment sums use indexmul. No double precision.

A few things to watch out for:

* Custom kernels take some time to launch. If your workload is small (small batches, networks
  or systems) and you're using a GPU, plain ``"pytorch"`` may be faster.
* The first batches may be slow, because each kernel has to compile the first time you use it.
  See `Autotuning the triton kernels`_.
* ``"triton"`` and ``"cupy"`` only work on the GPU. If your model is on the CPU, they use numba instead.
  Without numba, triton uses pytorch.
* ``USE_ENV_KERNELS = "sparse"`` can't handle two atoms that are neighbors more than once, which can happen
  in small periodic systems. In that case, set ``USE_ENV_KERNELS = "indexmul"`` and
  ``USE_INDEXMUL_KERNELS = "sparse"``.


Selecting Custom Kernels
------------------------

By default, ``USE_CUSTOM_KERNELS`` is ``"auto"``, and hippynn picks the best kernels it can find.
If you'd like to choose the package yourself, you can do that in a script::

    hippynn.custom_kernels.set_custom_kernels("numba")

or before you start python, with ``HIPPYNN_USE_CUSTOM_KERNELS=numba``. See :doc:`settings` for the
other ways to change a setting. You can ask for ``"triton"``, ``"numba"``, ``"cupy"``, ``"mps"`` or ``"pytorch"``.
You'll get an error if the package isn't available. If the package is there but doesn't have some of the
kernels, those use pytorch.

If you want to be sure that you're not running on plain pytorch by accident, use ``True``. It works
like ``"auto"``, but raises an error if there is nothing faster than pytorch. This is also what you get from
``set_custom_kernels()`` without an argument. ``False`` is the same as ``"pytorch"``.

Choosing for one type of kernel
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

There are four families of kernels, and each has a setting of its own. You probably won't need these
unless you're comparing kernels, or working around a problem with one of them.

.. list-table::
   :widths: 28 32 40
   :header-rows: 1

   * - Setting
     - What it's for
     - What ``"auto"`` tries, in order
   * - USE_ENV_KERNELS
     - The sum over neighbors in HIP-NN
     - triton, cupy, mps_indexmul, numba, pytorch
   * - USE_TENSOR_ENV_KERNELS
     - The same for tensors, in HIP-NN-TS and HIP-HOP-NN
     - triton_indexmul, triton, mps_indexmul, pytorch
   * - USE_INDEXMUL_KERNELS
     - `The indexmul Kernel`_
     - triton, mps, numba, sparse, pytorch
   * - USE_POLYNOMIAL_KERNELS
     - `Polynomial Invariants`_ in HIP-HOP-NN
     - triton_codegen, triton, mps, numba, pytorch

If you choose a package with ``USE_CUSTOM_KERNELS``, hippynn goes down the same list, but only tries that package
and pytorch. If you name a kernel in one of these four settings, you get exactly that one, or an error if it isn't
available. ``True`` means that anything on the list will do, except for ``"pytorch"``.

hippynn reads these settings when you call :func:`~hippynn.custom_kernels.set_custom_kernels`, so call it after
you change them. For example, let's use the triton version of indexmul for the sums in HIP-NN::

    import hippynn

    hippynn.settings.USE_ENV_KERNELS = "indexmul"
    hippynn.settings.USE_INDEXMUL_KERNELS = "triton"
    hippynn.custom_kernels.set_custom_kernels("auto")

Names such as ``"triton_indexmul"`` and ``"mps_indexmul"`` always use the triton or mps version of indexmul,
whatever ``USE_INDEXMUL_KERNELS`` is. With ``USE_TENSOR_ENV_KERNELS = "envsum"``, tensors use the same kernel as
the ordinary sums.

If something goes wrong
^^^^^^^^^^^^^^^^^^^^^^^

If you suspect a problem with your installation of numba, cupy or triton, run the same calculation with
``USE_CUSTOM_KERNELS = "pytorch"``, and leave the four settings above at ``"auto"``. The results should agree up to roundoff.

With ``"pytorch"``, hippynn compiles the sums with ``torch.compile`` if your system supports it. If that fails,
set ``USE_ENV_KERNELS = "pytorch_raw"``.


Autotuning the triton kernels
-----------------------------

The first time a triton kernel meets a new layer size, triton tries a few configurations and keeps the fastest one.
It tunes separately for small and large batches, so you may see a short delay a few times during a run.
You can change how hard it tries with ``TRITON_AUTOTUNE``:

* ``"off"`` takes one configuration without timing it. The kernel still has to compile.
* ``"fast"`` tries a few, and is the default.
* ``"moderate"`` and ``"full"`` try more. ``"full"`` can take several minutes.

If you change this setting, or switch to a different type of GPU in the same run, choose again with::

    hippynn.custom_kernels.clear_caches()

This also clears the sorted pairs, the orders of summation and the polynomials that hippynn keeps between batches.
Compiled kernels and timings stay on disk.

.. note::
   If you capture a CUDA graph, first run the calculation once with the same shapes and data types, including
   any derivatives that you want to capture. Autotuning may need to synchronize with the GPU, and CUDA doesn't
   allow that during the capture. Do this again if you clear the caches.


Detailed Explanation
--------------------

You don't need the rest of this page to use the kernels. Read on if you'd like to know how they work,
or if you want to write one.

Layers like the HIP-NN interaction layer are similar to convolutions, but for points that can be anywhere in space.
They can be awkward to write in pure pytorch. The simple way is to compute the message for every pair of atoms,
store them all, and then add them up. The memory this takes is approximately

.. math::

    O(N_\mathrm{pairs}N_\mathrm{sensitivities}N_\mathrm{features}).

The custom kernels add up each message as soon as they compute it, more or less like a multiplication
with a sparse matrix. Their memory is approximately

.. math::

    O(N_\mathrm{pairs}N_\mathrm{sensitivities} +
      N_\mathrm{atoms}N_\mathrm{features}N_\mathrm{sensitivities}).

An atom usually has many neighbors, so this is *much* less. The waste in pytorch grows with the
number of input features, so it matters least for a network with one interaction layer and few elements.
That's also the case where pytorch may be faster on a GPU, if your batches are small.

Now, let's look at the sum itself. For a pair :math:`p`, let :math:`p_i` and :math:`p_j` be the first
and second atom. The interaction sum is then

.. math::

    a'_{i,a} = \sum_{\nu,b} V^\nu_{a,b} e^{\nu}_{i,b}

    e^{\nu}_{i,b} = \sum_{p:p_i=i} s^\nu_{p} z_{p_j,b}

Here :math:`z` are the input features, :math:`s` are the sensitivities and :math:`V` are the
interaction weights. The result :math:`a'_{i,a}` is what the neighbors of atom :math:`i` contribute to the pre-activation.
We call the quantity in between, :math:`e`, the environment.

The kernel ``envsum`` computes :math:`e`. For the backwards pass, let :math:`g^\nu_{i,b}`
be the derivative of the loss :math:`L` with respect to :math:`e^\nu_{i,b}`. There are two more kernels,
``sensesum`` and ``featsum``, which compute

.. math::

    \frac{\partial L}{\partial s^\nu_p} = \sum_b g^\nu_{p_i,b} z_{p_j,b}

    \frac{\partial L}{\partial z_{j,b}} = \sum_{p:p_j=j}\sum_\nu g^\nu_{p_i,b} s^\nu_p.

These three functions form a closed system under automatic differentiation: you can compute
the derivatives of each one with the other two. That's why the same kernels also work when you train to forces,
which needs a second backwards pass.


Tensor Message Passing
----------------------

In HIP-NN-TS and HIP-HOP-NN, each pair of atoms also has a tensor.
For the vector interaction, for example, this is just the unit vector :math:`\hat{r}_p`
along the line joining the two atoms. If we call the components of the tensor
:math:`T^t_p`, the sum over neighbors becomes

.. math::

    e^{t,\nu}_{i,a} = \sum_{p:p_i=i} T^t_p s^\nu_p z_{p_j,a}.

The kernel for this is :func:`~hippynn.custom_kernels.tensor_envsum`. There are two ways to go about it:

* Multiply :math:`T` and :math:`s` for each pair first, and use the product in place of the sensitivities.
  This is what ``"triton_indexmul"``, ``"mps_indexmul"`` and ``"envsum"`` do. It's simple, and takes
  :math:`N_\mathrm{tensor}` times as much memory for the sensitivities.
* Multiply them inside of the loop over neighbors, so that you never store the product. This is what
  ``"triton"`` does.

On the CPU, hippynn uses the first way, with the kernel that you have for the ordinary sums.


Order of the Interaction Sum
----------------------------

Above, we first summed over the neighbors of each atom, and then multiplied by the interaction weights.
We could just as well multiply the features of each atom by the weights *before* summing over its neighbors.
For HIP-HOP-NN, that looks like this:

.. math::

    q^\nu_{j,a} = \sum_b V^\nu_{a,b} z_{j,b}

    m_{p,a} = \sum_\nu s^\nu_p q^\nu_{p_j,a}

    a'_{i,t,a} = \sum_{p:p_i=i} T^t_p m_{p,a}.

We call the first order ``"postmix"``, and the second one ``"premix"``. They give the same network with the same
parameters, up to roundoff, so you can switch at any time.

Which one is faster depends on your network. ``"premix"`` multiplies by :math:`V` only once per atom,
where ``"postmix"`` does it for each component of the tensor. It also has no environment to store.
On the other hand, its sum over neighbors involves the *output* features instead of the *input* features.
That can be a lot more work, for example in the first interaction layer of a network with few elements.

You can pick one with the setting ``INTERACTION_SCHEDULE``, or let hippynn decide:

* ``"auto"``, the default, times both and keeps the faster one. If one of them needs more than ten times
  as much arithmetic as the other, hippynn skips the timing and takes the cheaper one.
* ``"heuristic"`` only compares the amount of arithmetic, so it never runs both.

hippynn keeps this choice for later batches of a similar size. If you change the setting, call
``hippynn.custom_kernels.clear_caches()`` to choose again.

Some limits to keep in mind:

* Both options only look at the forward pass.
* If one order runs out of memory during the timing, you'll get a warning, and hippynn uses the other one.
  If you run out of memory later on, hippynn doesn't switch.
* With ``torch.compile``, the choice can't depend on sizes that vary between batches, so hippynn uses a simpler estimate.
* This applies to the interaction layers of HIP-NN, HIP-NN-TS and HIP-HOP-NN, but not to the invariants.


The indexmul Kernel
-------------------

All of the sums above have something in common. For each pair, you take a row from one array and a row from another,
multiply them, and add the result to a row of the output. :func:`~hippynn.custom_kernels.indexmul` does just that,
and you tell it which rows to use.

For example, to compute ``envsum``, take the sensitivities of pair :math:`p` and the features of atom :math:`p_j`,
and add their outer product to the environment of atom :math:`p_i`. For ``sensesum``, take the environment of
atom :math:`p_i` and the features of atom :math:`p_j`, and store their inner product for pair :math:`p`.
You can write the derivatives of ``indexmul`` with ``indexmul`` too, so training to forces also works.

HIP-HOP-NN uses it for the last two sums of ``"premix"``, which the code calls ``mixmsg`` and ``angsum``.
You can also use it for the ordinary sums in HIP-NN, with ``USE_ENV_KERNELS = "indexmul"``.

If you don't have numba or a GPU, ``"sparse"`` is worth a try. It uses the sparse matrices of pytorch, so it doesn't
need to store the products for all pairs. For small systems, setting up the matrix can take longer than the sum
itself. In that case, use ``"pytorch"``.

On Apple GPUs, ``"mps"`` uses Metal, which has no double precision.

To compare the speed of the different versions on your machine, run for example::

    python -m hippynn.custom_kernels.indexed_bilinear.test_speed_indexmul --all-cpu --accelerator cpu --medium 10

For the ordinary sums, use ``hippynn.custom_kernels.env.test_speed_env``, which takes the same options.


Polynomial Invariants
---------------------

HIP-HOP-NN takes the tensor features of each atom and computes quantities from them that don't change when you
rotate the system. For example, if one of the features is a vector :math:`v`, one of these is

.. math::

    v \cdot v = v_x^2 + v_y^2 + v_z^2.

On the left we have an inner product, and on the right we have a polynomial in the components
of :math:`v`. The same is true for the more complicated sums over tensor indices in HIP-HOP-NN.
The pytorch version, :func:`~hippynn.custom_kernels.polynomials.polynomials_pytorch.calc_invariants`,
does these sums directly. The custom kernels work out the coefficients of the polynomials once,
and then evaluate the same polynomials for every feature of every atom. You can call the one in use as
:func:`~hippynn.custom_kernels.hop_invariants`.

Polynomials have another advantage. If the invariants are
:math:`P_j(x)`, and :math:`g_j` is the derivative of the loss with respect to :math:`P_j`,
then the backwards pass needs

.. math::

    \frac{\partial L}{\partial x_i} = \sum_j g_j \frac{\partial P_j}{\partial x_i}.

This is itself a polynomial in :math:`x` and :math:`g`, so the same kernel works for
the backwards pass, and again when you train to forces.

For higher orders, some sums show up more than once. For example, Eq. (9) of
`Bolton et al. <https://arxiv.org/abs/2611.21308v1>`_ needs the same sum three times:

.. math::

    U_{xyz} = \sum_{ij} T^{(3)}_{xij} T^{(4)}_{ijyz}.

It can be much cheaper to compute :math:`U` first, and then use its components like any other feature.
The kernels do this for you where it pays off. If you're curious how they decide, see
:mod:`hippynn.custom_kernels.polynomials.hop_polynomials` and
:mod:`hippynn.custom_kernels.polynomials.fused_polynomials`.

On NVIDIA and AMD GPUs, there are three options for ``USE_POLYNOMIAL_KERNELS``:

* ``"triton_codegen"`` writes and compiles code for your set of polynomials. This is the one you get by default, if it's
  available. It needs an NVIDIA GPU and triton's experimental Gluon package. Compiling can take a few seconds,
  the first time that you need each order of derivative.
* ``"triton"`` looks up the coefficients in a table, and computes a group of invariants in one program.
* ``"triton_parallel"`` runs a separate program for each invariant. This may help if you have very few atoms or features.

The last two need ``triton>=3.3``. On Apple GPUs, ``"mps"`` works like ``"triton_codegen"``. On the CPU, all of them use numba
if you have it, and pytorch if you don't.

For ``l_max <= 1`` there are so few invariants that pytorch is faster, so the kernels use it for you.

.. note::
   If you use ``torch.compile`` with ``fullgraph=True``, run the calculation once without compiling it, so that
   the polynomials are ready before pytorch traces the calculation. If you call
   ``hippynn.custom_kernels.clear_caches()``, do this again and recompile.

To compare the speed with pytorch for each value of ``l_max``, with ``n_max=4``, run::

    python -m hippynn.custom_kernels.polynomials.test_speed_polynomials
