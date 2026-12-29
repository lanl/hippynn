# Plotting

- A plot is a subclass of `Plotter`. Its `parents` are the nodes whose values it needs, and `plt_fn` gets those values and draws.
- Calculations go into nodes, so that `plt_fn` only draws.
- `PlotMaker` runs on the CPU during training, for all validation data. Keep plots fast, and use histograms for many points.
- Label the axes, with units if the user gives them.
