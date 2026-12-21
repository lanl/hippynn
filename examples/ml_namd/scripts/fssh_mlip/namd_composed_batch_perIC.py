#!/usr/bin/env python3
"""Batched FSSH@MLIP (COMPOSED A+B) over N distinct ICs. IC count = --count (any N);
e.g. enol init3 production = 1000 reference ICs in 8 chunks of 125.
Same as namd_batch.py but driven by ComposedSurfaceHopping (frozen E+F Model A + NACR Model B).

PER-IC 422+idx VARIANT: each IC's FSSH hop RNG is seeded base + global_idx and drawn once per
step -- like-for-like with the PySEQM reference run_fssh_ref.py (torch.manual_seed(422+idx),
one draw/step). The stock driver seeds the GLOBAL torch RNG once per batch, so the vectorised
torch.rand(nmol) gives IC j the j-th of nmol draws from a SINGLE stream -> only `count` distinct
hop realisations, reused across chunks (IC j == IC count*k+j). This variant replaces that single
draw site in SurfaceHoppingDynamics._attempt_hop (master_src/seqm, line 1372) with a per-IC
generator seeded base+(start+i), via a driver-side monkeypatch that leaves shared master_src/seqm
untouched. Device/engine differ from the CPU PySEQM reference by necessity (MLIP is GPU); the
SEEDING SCHEME (each of the 1000 ICs seeded base+idx, one draw/step) is replicated exactly.
"""
import argparse
import os
from pathlib import Path
import numpy as np
import torch
from hippynn_fssh import pairs, states
from hippynn_fssh_composed import ComposedSurfaceHopping
from seqm.api import Constants, Molecule
from namd_common import add_dynamics_args, load_batch, finish

# ---- per-IC hop seeding monkeypatch (see module docstring) ----
from seqm.NonadiabaticDynamics import SurfaceHoppingDynamics as _SHD
_ORIG_ATTEMPT_HOP = _SHD._attempt_hop


def _attempt_hop_perIC(self):
    gens = getattr(self, "_hop_gens", None)
    if gens is None:
        return _ORIG_ATTEMPT_HOP(self)          # unpatched fallback (no per-IC seeds attached)
    nmol = int(self._active_states.shape[0])
    dev = self._active_states.device
    _real_rand = torch.rand
    _state = {"done": False}

    def _patched_rand(*args, **kw):
        # intercept exactly the single hop draw: torch.rand(nmol, device=device)
        if (not _state["done"]) and len(args) == 1 and isinstance(args[0], int) and args[0] == nmol:
            _state["done"] = True
            out = _real_rand(nmol, device=dev)                       # preserve original dtype/layout
            for _i in range(nmol):
                out[_i] = _real_rand(1, generator=gens[_i], device=dev)[0]
            _log = os.environ.get("HOP_RLOG")
            if _log:
                self._hop_step = getattr(self, "_hop_step", 0) + 1
                gidx = self._hop_global_idx
                with open(_log, "a") as _f:
                    for _i in range(nmol):
                        _f.write(f"{self._hop_step} {gidx[_i]} {float(out[_i]):.17g}\n")
            return out
        return _real_rand(*args, **kw)

    torch.rand = _patched_rand
    try:
        return _ORIG_ATTEMPT_HOP(self)
    finally:
        torch.rand = _real_rand


_SHD._attempt_hop = _attempt_hop_perIC


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modelA-dir", required=True)
    p.add_argument("--modelB-dir", required=True)
    add_dynamics_args(p, default_prefix="d1c")
    a = p.parse_args()

    dev, label, need, mol, N, s, output = load_batch(a)
    dyn = ComposedSurfaceHopping(a.modelA_dir, a.modelB_dir, label, a.initial_state,
                                 a.timestep, a.temperature, output, str(dev), a.friction).to(dev)
    # per-IC 422+idx hop seeds: IC at batch position i has global index s+i, seeded base+(s+i).
    dyn._hop_global_idx = [s + i for i in range(N)]
    dyn._hop_gens = [torch.Generator(device=dev).manual_seed(int(a.seed) + s + i) for i in range(N)]
    print(f"PER-IC SEED ACTIVE: base={a.seed} global_idx={s}..{s + N - 1} "
          f"(hop_seed[i]=base+global_idx[i]; IC{s}->{int(a.seed) + s})", flush=True)
    print(f"D1 COMPOSED A+B batched FSSH@MLIP: N={N} (start={s}) states={label} "
          f"nsteps={a.nsteps} dt={a.timestep} dev={dev}", flush=True)
    finish(dyn, mol, a, N, s, "D1_COMPOSED_DONE")


if __name__ == "__main__":
    main()
