# Networks

- A network is a module that takes the encoded species and the pairs, and returns a list of features for each atom: the input first, then
  one for each interaction layer. The heads in `layers/targets.py` read all of them.
- `feature_sizes` gives the sizes of that list.
- Provide `interaction_layers`, `sensitivity_layers` and `regularization_params`, which plots and losses use.
- A variant is a subclass that changes the interaction layer, as `HipnnVec` does. New interaction layers go in `layers/hiplayers`.
- The matching node is in `graphs/nodes/networks.py`.
- Test that the energy stays the same when the system is rotated, shifted, or its atoms are reordered.
