#!/usr/bin/env python3
"""Energy + Force only inference -- a thin front-end over ``multistate_ef_nacr_inference_hiphop.py``.

The full E/F/NACR CLI already degenerates to exactly this tool when run with ``--no-nacr`` (its own
docstring says so; the GDV inputs are pruned away and the computed sE/E_abs/gap/F are identical). To
remove the duplicated E+F plumbing, this script now forwards to that CLI with NACR disabled, so the
old command line still works. This tool's historical defaults (--chunk 100, --output-prefix
multistate_ef) are preserved when the caller does not set them.

Usage is unchanged, e.g.:
  python multistate_ef_inference_hiphop.py --model-dir <DIR> --xyz-file geom.xyz --states 0,1,2,3

Developer: Ajay Khanna  (LANL / Triad National Security, LLC.)
"""
import sys

import multistate_ef_nacr_inference_hiphop as _impl


def main():
    argv = sys.argv[1:]
    inject = ["--no-nacr"]
    if not any(t == "--output-prefix" or t.startswith("--output-prefix=") for t in argv):
        inject += ["--output-prefix", "multistate_ef"]
    if not any(t == "--chunk" or t.startswith("--chunk=") for t in argv):
        inject += ["--chunk", "100"]
    sys.argv = [sys.argv[0]] + argv + inject
    _impl.main()


if __name__ == "__main__":
    main()
