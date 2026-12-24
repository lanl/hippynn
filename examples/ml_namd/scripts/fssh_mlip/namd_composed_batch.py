#!/usr/bin/env python3
"""Batched FSSH@MLIP over N distinct initial conditions using the COMPOSED A+B driver.

Scientific purpose
------------------
Launch N independent surface-hopping trajectories (one per initial condition) driven by
:class:`ComposedSurfaceHopping` (frozen E+F Model A + decoupled NACR Model B). ``--count`` selects
how many ICs from the coordinate/velocity arrays to run; production splits the full set into chunks
(e.g. enol init3 = 1000 reference ICs in 8 chunks of 125). Identical to ``namd_batch.py`` except for
the composed driver. (For the per-IC 422+idx reference-matched seeding, use
``namd_composed_batch_perIC.py``.)

The IC loading, batched ``Molecule`` build, and run/hop-log/sentinel scaffolding are shared via
:mod:`namd_common`.

Inputs (CLI)
------------
- ``--modelA-dir`` / ``--modelB-dir`` : trained Model A (E+F) and Model B (dENACR) directories.
- ``--coords-npy`` / ``--vel-npy`` / ``--z-npy`` : initial positions (N, n_atoms, 3), velocities, and
  atomic numbers (n_atoms,) for the IC set.
- ``--states`` (e.g. ``"0,1,2,3"``), ``--nacr-pairs`` (e.g. ``"12,13,23"``), ``--initial-state``.
- ``--start`` / ``--count`` : slice [start, start+count) of the IC arrays (count<=0 means all).
- dynamics knobs: ``--nsteps``, ``--timestep`` [fs], ``--temperature`` [K], ``--friction``, ``--seed``.
- IO: ``--device``, ``--output-dir``, ``--output-prefix``, ``--log-interval``, ``--trajectory-interval``.

Outputs
-------
Per-trajectory PySEQM h5 + xyz files under ``--output-dir`` with the given prefix, plus a hop-event
log dumped at the end. Prints a start banner and a ``D1_COMPOSED_DONE`` sentinel on completion.
"""

__developer__ = "Ajay Khanna"
__place__ = "LANL/Sergei Lab"
__date__ = "Sep-01-2026"
__project__ = "ml_namd"

import argparse

from hippynn_fssh_composed import ComposedSurfaceHopping
from namd_common import add_dynamics_args, load_batch, finish


def main():
    """Parse arguments, build the IC batch as one PySEQM ``Molecule``, and run FSSH for all ICs."""
    p = argparse.ArgumentParser()
    p.add_argument("--modelA-dir", required=True)
    p.add_argument("--modelB-dir", required=True)
    add_dynamics_args(p, default_prefix="d1c")
    a = p.parse_args()

    dev, label, need, mol, N, s, output = load_batch(a)
    dyn = ComposedSurfaceHopping(a.modelA_dir, a.modelB_dir, label, a.initial_state,
                                 a.timestep, a.temperature, output, str(dev), a.friction).to(dev)
    print(f"D1 COMPOSED A+B batched FSSH@MLIP: N={N} (start={s}) states={label} "
          f"nsteps={a.nsteps} dt={a.timestep} dev={dev}", flush=True)
    finish(dyn, mol, a, N, s, "D1_COMPOSED_DONE")


if __name__ == "__main__":
    main()
