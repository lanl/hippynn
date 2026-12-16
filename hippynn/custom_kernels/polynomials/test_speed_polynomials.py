"""
Compares the speed of the different implementations of hop_invariants.

By default we use n_max = 4 for each value of l_max. We time the forward,
backwards and double-backwards passes separately, using ``create_graph=True``
in the first backwards pass as in training to forces.

Use ``--pytorch-l-max -1`` to time the custom kernels even for small values
of l_max where we would ordinarily revert to pytorch (see ``PYTORCH_L_MAX``).
"""

import importlib

import torch

from ..registry import PolynomialKernels
from ..env.test_env import TimerHolder
from ...layers.hiplayers.tensors import cmaps

STAGES = ("forward", "backward", "double backward")


def time_hop_invariants(hop_invariants, l_max, n_max, x, C, timers):
    with timers[0].add():
        out = hop_invariants(l_max, n_max, x, C)
    with timers[1].add():
        (grad_x,) = torch.autograd.grad(out, x, torch.ones_like(out), create_graph=True)
    with timers[2].add():
        if grad_x.requires_grad:  # Gradients of linear invariants (l_max=0) may be constant.
            torch.autograd.grad(grad_x, x, torch.ones_like(grad_x))


def check_speed(implementation, compare_against, l_max, n_max, n_points, n_repetitions, device, dtype):
    # As in HopInvariantLayer, use the same basis tensors each time so we
    # don't have to recompute the coefficients for every call.
    C = [c.to(device, dtype) for c in cmaps.values()]
    results = {}
    for impl in (compare_against, implementation):
        hop_invariants = PolynomialKernels.get_implementation(impl).hop_invariants
        timers = [TimerHolder(f"{impl}_{stage}", device=device) for stage in STAGES]
        warmup = [TimerHolder("warmup", device=device) for _ in STAGES]
        x = torch.randn(n_points, (l_max + 1) ** 2, device=device, dtype=dtype, requires_grad=True)
        time_hop_invariants(hop_invariants, l_max, n_max, x, C, warmup)
        for i in range(n_repetitions):
            x = torch.randn(n_points, (l_max + 1) ** 2, device=device, dtype=dtype, requires_grad=True)
            time_hop_invariants(hop_invariants, l_max, n_max, x, C, timers)
        results[impl] = [t.to_dict() for t in timers]

    for stage, t_comp, t_impl in zip(STAGES, results[compare_against], results[implementation], strict=True):
        speedup = t_comp["median"] / t_impl["median"]
        print(
            f"  {stage:>15}: {compare_against} {t_comp['median']:.3e}s, " f"{implementation} {t_impl['median']:.3e}s, speedup {speedup:.2f}"
        )
    return results


def main(args=None):
    if args is None:
        args = parse_args()

    for impl in [args.compare_against, *args.implementations]:
        PolynomialKernels.get_implementation(impl)  # Error early if implementation does not exist.

    if args.pytorch_l_max is not None:
        for impl in args.implementations:
            module = PolynomialKernels.get_implementation(impl).hop_invariants.__module__
            importlib.import_module(module).PYTORCH_L_MAX = args.pytorch_l_max

    device = torch.device(args.accelerator)
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(args.seed)

    results = {}
    for impl in args.implementations:
        for l_max in args.l_max:
            for n_points in args.n_points:
                print(f"{impl} vs {args.compare_against}, l_max={l_max}, n_max={args.n_max}, n_points={n_points}:")
                results[impl, l_max, n_points] = check_speed(
                    impl, args.compare_against, l_max, args.n_max, n_points, args.repetitions, device, dtype
                )
    return results


def parse_args():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("implementations", type=str, nargs="*", default=["triton"], help="Implementation(s) to test.")
    parser.add_argument("--compare-against", type=str, default="pytorch", help="Implementation to compare speed with.")
    parser.add_argument("--l-max", type=int, nargs="+", default=[0, 1, 2, 3], help="Tensor orders to test.")
    parser.add_argument("--pytorch-l-max", type=int, default=None, help="Override PYTORCH_L_MAX of the implementations.")
    parser.add_argument("--n-max", type=int, default=4, help="Maximum number of tensors in each invariant.")
    parser.add_argument(
        "--n-points",
        type=int,
        nargs="+",
        default=[10_000, 100_000, 1_000_000],
        help="Number of tensor features (atoms times features) to test.",
    )
    parser.add_argument("--repetitions", type=int, default=20, help="Repetitions for each test.")
    parser.add_argument("--dtype", type=str, default="float32", help="Floating point type.")
    parser.add_argument("--accelerator", type=str, default="cuda", help="Device to use.")
    parser.add_argument("--seed", type=int, default=0, help="Seed")
    return parser.parse_args()


if __name__ == "__main__":
    main()
