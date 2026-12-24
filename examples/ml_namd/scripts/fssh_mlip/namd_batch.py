#!/usr/bin/env python3
"""Batched FSSH@MLIP over N distinct initial conditions using the JOINT single-model driver.

Scientific purpose
------------------
Launch N independent surface-hopping trajectories driven by :class:`HiphopSurfaceHopping`, where a
single JOINT MLIP supplies energies, forces, and NAC vectors. Sibling of ``namd_composed_batch.py``
(which instead uses the decoupled composed A+B driver); this one is kept for the joint-model path.

Unlike a single-geometry runner that repeats ONE geometry ``ntraj`` times, this loads N distinct
``(R0, V0)`` from ``.npy`` and propagates them as one batched FSSH. FSSH@MLIP has no cuSOLVER CIS
eigensolve (the MLIP supplies E/F/NACR), so batched GPU propagation is safe and fast.
``--start``/``--count`` slice the IC set so a SLURM array can fan chunks across GPUs.

The IC loading, batched ``Molecule`` build, and run/hop-log/sentinel scaffolding are shared with the
composed drivers via :mod:`namd_common`.

Inputs (CLI)
------------
- ``--model-dir`` : trained joint MLIP directory.
- ``--coords-npy`` (N, A, 3) [Angstrom], ``--vel-npy`` (N, A, 3) [Angstrom/fs], ``--z-npy`` (A,) atomic numbers.
- ``--states`` (e.g. ``"0,1,2,3"``), ``--nacr-pairs`` (e.g. ``"12,13,23"``), ``--initial-state``.
- ``--start`` / ``--count`` : slice [start, start+count) of the IC arrays (0 = all from start).
- dynamics: ``--nsteps``, ``--timestep`` [fs], ``--temperature`` [K], ``--friction``, ``--seed``.
- IO: ``--device``, ``--output-dir``, ``--output-prefix``, ``--log-interval``, ``--trajectory-interval``.

Outputs
-------
Per-trajectory PySEQM h5 + xyz under ``--output-dir``; a hop-event log at the end; a
``D1_JOINT_DONE`` sentinel on completion.
"""

__developer__ = "Ajay Khanna"
__place__ = "LANL/Sergei Lab"
__date__ = "Sep-01-2026"
__project__ = "ml_namd"

import argparse

from hippynn_fssh import HiphopSurfaceHopping
from namd_common import add_dynamics_args, load_batch, finish


def main():
    """Parse arguments, build the IC batch as one PySEQM ``Molecule``, and run joint-model FSSH."""
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    add_dynamics_args(p, default_prefix="d1")
    a = p.parse_args()

    dev, label, need, mol, N, s, output = load_batch(a)
    dyn = HiphopSurfaceHopping(a.model_dir, label, a.initial_state, a.timestep,
                               a.temperature, output, str(dev), a.friction).to(dev)
    print(f"D1 JOINT batched FSSH@MLIP: N={N} (start={s}) states={label} "
          f"pairs={need} nsteps={a.nsteps} dt={a.timestep} dev={dev}", flush=True)
    finish(dyn, mol, a, N, s, "D1_JOINT_DONE")


if __name__ == "__main__":
    main()
