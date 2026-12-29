# Training

- The parts have separate jobs: `assembly.py` builds the modules from the loss, `routines.py` has the loop, `controllers.py` decides on the
  learning rate, batch size and stopping, `metric_tracker.py` keeps the best model, and `checkpoints.py` saves.
- Look for a way to do it with a loss node, a scheduler or a callback before changing `training_loop`.
- A scheduler with a `set_controller` method can change more than the learning rate, as `RaiseBatchSizeOnPlateau` does.
- New state needed after a restart goes in the `state_dict` of the controller or scheduler, and older checkpoints must still load.
- New ways to step an optimizer go in `step_functions.py`.
- Settings of a training go in `SetupParams`, with their description in its docstring.
- `lightning_trainer.py` is a second way to train. Check whether a change is needed there too.
