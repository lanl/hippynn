# Interfaces

- Each is a subpackage that imports its optional package. `hippynn/__init__.py` imports it only if that package is there.
- Nodes for one interface live in its subpackage, never directly in `interfaces`. The serializer needs this to find them.
- A function sets up the graph (`setup_LAMMPS_graph`), by copying the energy's graph and replacing its pair finders with the pairs of the
  other program. A thin class then converts units and types, and calls the module.
- The order of the inputs in that class must match the order in the graph.
- Units are arguments, and their conversion happens at this border only. Check energy, forces and stress, each against a known answer.
- Check the direction and the sign of the pairs that the other program gives.
- Test against the same model run with `Predictor`, for a periodic system too.
