# Serializer

`savegraph` and `loadgraph` store a graph as plain data, as text if wanted. `types.py` has the records, `registry.py` finds node classes, and
`processor.py` converts.

- A node with `AutoModule` needs no code here. For others, list what `__init__` needs in `serialization_attributes`, or write `to_record`
  and `from_record` on the node.
- A node class is found by its name and the subpackage it is in, so moving or renaming one breaks files that people have saved.
- Raise `PROTOCOL_VERSION` if the records change in a way that older files can't be read.
- Loading plain data must never run code from the file.
- Test by saving, loading, and comparing the outputs of both graphs.
