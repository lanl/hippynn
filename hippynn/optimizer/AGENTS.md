# Geometry optimization

This is for the positions of atoms. Optimizers for training come from pytorch.

- An algorithm is a subclass of `GeometryOptimizer` with `reset` and `step`. It takes forces, and sets `stop_signal` when all systems are done.
- `Optimizer` in `batch_optimizer.py` runs the model and hands the forces to the algorithm.
- All systems of a batch move together, but each has its own step size and history.
- Compare with ASE's version of the same algorithm, one system at a time.
