#!/usr/bin/env python
"""Shared primitives for the FSSH ensemble harvesters.

The harvesters under ``scripts/analysis/`` (harvest_clean, harvest_topo, harvest_fssh_full) and
``scripts/fssh_pyseqm/`` (fixedN_harvest, survivors_ensemble, harvest_enol_ref) each answer a
different question with its own CLI and output schema, but they all opened the per-trajectory h5
the same way, detected alive/survivor the same way, and computed the per-state ``|c|^2`` the same
way. Those byte-identical primitives were copy-pasted into all six; they are factored out here so
there is one source. Each harvester keeps its own normalization, screening, and output -- only
these primitives moved, and their values are unchanged.

Developer: Ajay Khanna  (LANL / Triad National Security, LLC.)
"""
from __future__ import annotations

__developer__ = "Ajay Khanna"
__place__ = "LANL/Sergei Lab"
__date__ = "Dec-19-2026"
__project__ = "ml_namd"

import numpy as np
import h5py

# h5 dataset paths written by the PySEQM/MLIP FSSH driver (identical across all trajectory files).
SE_KEY = "data/excitation/state_energies"
ACT_KEY = "data/nonadiabatic/active_surface"
AMP_KEY = "data/nonadiabatic/electronic_amplitudes"


def read_traj(path, *, coords=False, atoms=False, steps=False):
    """Open one trajectory h5 and return ``(se, act, amp)`` plus any requested extras, in order
    ``(se, act, amp[, co][, Z][, steps])``.

    ``se``  = state energies ``(NF, NS)``; ``act`` = active surface ``(NF,)`` (ravelled);
    ``amp`` = electronic amplitudes ``(NF, NEXC, 2)``. Optional: ``co`` coordinates ``(NF, nat, 3)``,
    ``Z`` atomic numbers ``(nat,)`` int, ``steps`` step index. Raises on an unreadable file; callers
    wrap this in try/except and count the failure, exactly as before.
    """
    with h5py.File(path, "r") as h:
        out = [np.asarray(h[SE_KEY][:]),
               np.asarray(h[ACT_KEY][:]).ravel(),
               np.asarray(h[AMP_KEY][:])]
        if coords:
            out.append(np.asarray(h["coordinates/values"][:]))
        if atoms:
            out.append(np.asarray(h["atoms"][:]).ravel().astype(int))
        if steps:
            out.append(np.asarray(h["data/nonadiabatic/steps"][:]))
    return tuple(out)


def alive_mask(se):
    """Per-frame alive mask = any state energy != 0 (the driver zero-fills after termination)."""
    return np.any(se != 0.0, axis=1)


def is_survivor(se):
    """True if the trajectory is still alive at its final frame."""
    return bool(np.any(se[-1] != 0.0))


def amp_c2_norm(amp):
    """Per-state excited ``|c|^2`` and its per-frame sum.

    ``amp`` is ``(..., NEXC, 2)``; returns ``p`` ``(..., NEXC)`` = ``amp[...,0]**2 + amp[...,1]**2``
    and ``norm`` ``(...,)`` = ``p.sum(-1)``. Overflow/invalid warnings are suppressed (NaN/inf are
    propagated unchanged for the callers' finiteness screens); the returned values are identical to
    the former inline computation.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        p = amp[..., 0] ** 2 + amp[..., 1] ** 2
        norm = p.sum(-1)
    return p, norm
