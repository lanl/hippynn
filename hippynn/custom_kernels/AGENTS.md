# Custom kernels

Fast versions of the sums over pairs and of the HIP-HOP-NN polynomials. The user guide is `docs/source/user_guide/ckernels.rst`.

- The pytorch version defines the right answer. Every other version must agree with it, including first and second derivatives.
- Register an implementation by making an instance of its family's class from `registry.py`, and import the file in
  `populate_custom_kernel_availability`. The name starts with the package, as in `triton_codegen`.
- Names in `recommended` are chosen automatically, in that order. Add one only with timings that show it is faster.
- Raise `ImportError` with a reason if something is missing. The user gets a warning, and the other versions still work.
- The derivatives of `envsum`, `sensesum` and `featsum` use each other, so write and register all three together.
- Handle zero pairs, and atoms without pairs.
- The tests in `tests/test_kernels_*.py` pick up every registered version. Those for a GPU skip without one, so say if they did not run.
- Give timings with the hardware, the sizes, and whether compilation is included. `env/test_speed_env.py` measures them.
