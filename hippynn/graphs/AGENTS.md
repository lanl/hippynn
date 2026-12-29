# Graphs and nodes

- Functions that search or change graphs are in `gops.py`, and searches from a node are in `nodes/base/node_functions.py`. Look there before
  you write a loop over parents or children.
- `copy_subgraph` gives a copy, while `replace_node` changes the graph that it is given. Say in the docstring which one a new function does.
- Conversions between index types are in `indextransformers/`, registered with `@register_index_transformer`. They are found automatically,
  so a node never calls them by name.

## Nodes

```python
class DipoleNode(AutoModule, ChargeMomentNode):
    """
    Compute the dipole of point charges.
    """

    auto_module_class = physics_layers.Dipole
    index_state = IdxType.Systems
```

- The name ends in `Node`. Loss nodes (`MSELoss`), pair finders (`OpenPairIndexer`) and networks (`Hipnn`) are the exceptions.
- Export each node from its subpackage of `graphs/nodes`, so that users write `physics.DipoleNode`. A node in `nodes/physics/charges.py` is
  imported in `nodes/physics/__init__.py`. The serializer also finds nodes by this name, so it must be unique within the subpackage.
- Bases go from the specific to the general: tags, `ExpandParents`, `AutoModule`, then `SingleNode` or `MultiNode`.
- Class attributes describe the node: `input_names`, `output_names`, `output_index_states`, `main_output_name`, `auto_module_class`,
  `auto_module_kwargs`. Tuples are written without parentheses if they fit on one line.
- `input_names` match the arguments of the module's `forward`.
- Every output has an `IdxType`. Use `None` only if none of them applies.
- `__init__(self, name, parents, <settings>, module="auto", **kwargs)`: the name and parents come first, and `**kwargs` goes to `super().__init__`.
  Settings of the module go through `auto_module_kwargs` or `module_kwargs`.
- Nodes hold no tensors and do no math. If `__init__` computes something, it belongs in the module.
- Accept a node or one of its outputs. `node.main_output` works for both.

### Parent expansion

Methods with `@parent_expander.match(...)` turn what the user gives into what the module needs. Each takes one step:

```python
    @parent_expander.match(Charges)
    def expansion0(self, charges, *, purpose, **kwargs):
        return charges, find_unique_relative(charges, PositionsNode, why_desc=purpose)

    @parent_expander.match(Charges, PositionsNode)
    def expansion1(self, charges, positions, *, purpose, **kwargs):
        encoder, pidxer = acquire_encoding_padding((charges, positions), species_set=None, purpose=purpose)
        return charges, positions, pidxer

    parent_expander.assertlen(4)
    parent_expander.get_main_outputs()
    parent_expander.require_idx_states(IdxType.Atoms, IdxType.Atoms, None, None)
```

- Call them `expand0`, `expand1`, ... or `expansion0`, `expansion1`, ..., as in the rest of the file, in the order in which they apply.
  Give each its own name. A later method with the same name hides
  the earlier one from subclasses.
- Forms of a base class are applied before those of its subclass.
- Pass `why_desc=purpose` to searches, so that an error says which node was being built.
- End with `assertlen`, `get_main_outputs` and `require_idx_states`. The last one also converts between padded and flat forms.
- Match on tags such as `Charges`, so that other nodes which give charges work too.
- If the search finds several candidates, let it raise. The user can then pass the parents they mean.
