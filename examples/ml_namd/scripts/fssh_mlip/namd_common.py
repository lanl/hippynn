#!/usr/bin/env python3
"""Shared batch-runner scaffolding for the FSSH@MLIP drivers.

``namd_batch.py`` (joint), ``namd_composed_batch.py`` (composed A+B), and
``namd_composed_batch_perIC.py`` (composed + per-IC 422+idx seeding) all parsed the same dynamics
arguments, loaded ``(R0, V0, Z)`` the same way, built the same batched PySEQM ``Molecule``, and
finished with the same ``dyn.run`` + hop-log dump + sentinel. Those byte-identical pieces live here
so there is one source. Each driver keeps its own model-directory argument(s), its own banner, its
own sentinel string, and -- for the perIC driver -- its per-IC hop-seeding (which is intentionally
NOT in this module, so it applies only to that driver).

Developer: Ajay Khanna  (LANL / Triad National Security, LLC.)
"""
from pathlib import Path

import numpy as np
import torch

from hippynn_fssh import pairs, states
from seqm.api import Constants, Molecule


def add_dynamics_args(p, *, default_prefix):
    """Add the shared IC / dynamics / IO arguments to an ``argparse`` parser.

    The model-directory argument(s) are added by each driver before this call (``--model-dir`` for
    the joint driver, ``--modelA-dir``/``--modelB-dir`` for the composed drivers). ``default_prefix``
    sets the per-driver ``--output-prefix`` default.
    """
    p.add_argument("--coords-npy", required=True, help="(N,A,3) Angstrom")
    p.add_argument("--vel-npy", required=True, help="(N,A,3) Angstrom/fs")
    p.add_argument("--z-npy", required=True, help="(A,) atomic numbers")
    p.add_argument("--states", default="0,1,2,3")
    p.add_argument("--initial-state", type=int, default=3)
    p.add_argument("--nacr-pairs", default="12,13,23")
    p.add_argument("--nsteps", type=int, default=5000)
    p.add_argument("--timestep", type=float, default=0.1)
    p.add_argument("--temperature", type=float, default=300.0)
    p.add_argument("--friction", type=float)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=0, help="0 = all from --start")
    p.add_argument("--seed", type=int, default=422)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--output-prefix", default=default_prefix)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--trajectory-interval", type=int, default=10)
    return p


def load_batch(a):
    """Validate the pair spec, pick the device, load+slice the ICs, and build the batched Molecule.

    Returns ``(dev, label, need, mol, N, s, output)``. Sets the global torch seed (``--seed``) just
    before building the molecule, exactly as the standalone drivers did.
    """
    label = states(a.states)
    need = pairs(label)
    if a.nacr_pairs and set(a.nacr_pairs.split(",")) != set(need):
        raise ValueError(f"--nacr-pairs must be {','.join(need)}")
    dev = torch.device(a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu")

    # Load the IC arrays and slice the requested [start, start+count) window (N trajectories, A atoms).
    R = np.load(a.coords_npy); V = np.load(a.vel_npy); Z1 = np.load(a.z_npy)
    s = a.start; e = (s + a.count) if a.count > 0 else R.shape[0]
    R = R[s:e]; V = V[s:e]
    N, A = R.shape[0], R.shape[1]
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    output = {
        "molid": list(range(N)), "prefix": str(out / a.output_prefix),
        "print every": a.log_interval, "xyz": a.trajectory_interval, "checkpoint every": 0,
        "h5": {"data": a.log_interval, "coordinates": a.trajectory_interval,
               "velocities": a.trajectory_interval, "forces": a.trajectory_interval,
               "nonadiabatic": a.log_interval},
    }
    torch.manual_seed(a.seed)
    Zt = torch.as_tensor(Z1, dtype=torch.long, device=dev).unsqueeze(0).repeat(N, 1)
    Rt = torch.as_tensor(R, dtype=torch.float64, device=dev)
    mol = Molecule(Constants().to(dev),
                   {"method": "AM1", "scf_eps": 1.0, "scf_converger": [-1]}, Rt, Zt).to(dev)
    mol.velocities = torch.as_tensor(V, dtype=mol.coordinates.dtype, device=dev).clone()
    return dev, label, need, mol, N, s, output


def finish(dyn, mol, a, N, s, sentinel):
    """Run the batched FSSH, dump the per-molecule hop-event log, and print the completion sentinel."""
    dyn.run(mol, a.nsteps, reuse_P=False, remove_com=None, seed=a.seed)
    try:
        dyn._print_hop_log()   # accepted/frustrated hop events per molecule (hop-type analysis)
    except Exception as _e:
        print(f"[hop_log dump failed: {_e}]", flush=True)
    print(f"{sentinel} N={N} start={s}", flush=True)
