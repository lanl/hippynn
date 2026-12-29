# Layers

Plain modules that work on tensors. They know nothing of nodes.

- `forward` takes tensors in the order (features or values, pair or atom indices, sizes), and returns a tensor or a tuple of tensors.
  A module with several outputs returns all of them. The node gives them names.
- Atom data are flat, with one row per real atom: `(n_atoms, n_features)`. Pairs are `(n_pairs, ...)`. A system-level scalar is `(n_systems, 1)`,
  so keep the last dimension. Padded forms such as `(n_systems, n_atoms_max, 3)` are for input and output, and index types convert them.
- Avoid loops over atoms, pairs or systems. Sum with `index_add_`, `indexers.MolSummer`, or `custom_kernels`.
- Pass `dtype=` and `device=` from an input when making a tensor. Constants are registered with `register_buffer`.
- Nothing may assume that a batch has any pairs.
- Hyperparameters are arguments of `__init__`, in plain types where possible, since they are saved as text by `savegraph`.
- Forces come from `autograd`. Custom derivatives need `gradcheck` and `gradgradcheck` tests, since training to forces takes second derivatives.
- Pair finders are in `pairs/`. Each must give the same pairs as the others, see `tests/test_neighbor_impls.py`.
