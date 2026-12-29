# Databases

- One class for each storage format, which the user picks directly: `NPZDatabase(file, inputs, targets, seed=..., ...)`.
- The arguments that say where the data are come first, then `inputs` and `targets`. All others go on to `Database.__init__`.
- `load_arrays` returns a dictionary of arrays, with one row per system. `Database` does the splitting, batching and moving to a device.
- Convert `float64` data to the default type of pytorch, as the other classes do.
- Inherit from `Restartable`, and set `self.restarter = self.make_restarter(...)` with the same arguments, so that training can restart.
- With `allow_unfound=False`, load only the arrays in `inputs` and `targets`.
- Pad with species 0. Splits must be the same for the same seed.
- Print only if `quiet` is false.
- Features for all databases go in `Database`. If one can't work for every format, it gets a class of its own.
