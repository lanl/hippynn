# Molecular dynamics

- A `Variable` holds the data, a `VariableUpdater` changes them at each step, and `MolecularDynamics` runs the model between
  `pre_step` and `post_step`. A new integrator or thermostat is a new `VariableUpdater`, with its data listed in `required_variable_data`.
- Data are batched, with systems first. Avoid loops over systems.
- Units are those of `ase.units`, and the defaults are eV, Angstrom and fs.
- Test the physics: conserved energy, the temperature that a thermostat reaches, and how the error falls with the time step.
- `md.py` needs `ase`, and `readers.py` needs `MDAnalysis`. The rest must import without them.
