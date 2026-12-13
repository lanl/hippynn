"""Triton autotuning for the interaction kernels."""

from functools import cache
import inspect

import torch
import triton

from .._settings_setup import autotune_handler, settings

# At 128 elements per thread, a single 64-lane wavefront can cover twice
# the area of a 32-lane warp. Try both orientations of the larger tiles.
WIDE_TILES = ((32, 256), (64, 128), (128, 64), (256, 32))


def autotuner(kernel, device, key, candidates, *, owners, reset_to_zero=()):
    """Build the candidate list only on a cache miss, using the actual kernel arguments.

    For a given device, level and grid size class, candidates must depend
    only on the tuning key and tensor dtypes, which triton adds to the key.

    Each owner (atom or pair) needs at least one program. With fewer than
    eight owners per multiprocessor, moderate also tries narrower output
    tiles to give the GPU more programs to run in parallel.
    """
    level = autotune_handler(settings.TRITON_AUTOTUNE)
    small_grid = level == "moderate" and owners < 8 * torch.cuda.get_device_properties(device).multi_processor_count
    # Separate the tuners without adding the exact batch size to the key.
    # Full already searches the small tiles regardless of grid size.
    return _autotuner(kernel, device, level, key, candidates, small_grid, reset_to_zero)


@cache
def _autotuner(kernel, device, level, key, candidates, small_grid, reset_to_zero):
    warp_size = torch.cuda.get_device_properties(device).warp_size

    def generate(configs, nargs, **kwargs):
        # Clipping blocks to the input dimensions can give duplicate tiles.
        # Keep the preferred one first: with a single choice Triton skips timing.
        choices = candidates(kernel, {**nargs, **kwargs}, level, warp_size, small_grid)
        if level == "off":
            return [next(choices)]
        return list(dict.fromkeys(choices))

    # Older versions of Triton can cache compiled kernels but not timings.
    options = {"cache_results": True} if "cache_results" in inspect.signature(triton.autotune).parameters else {}
    return triton.autotune(
        # At least two initial configurations are needed for early_config_prune to run.
        configs=[triton.Config({}, num_warps=w) for w in (1, 2)],
        key=key,
        prune_configs_by={"early_config_prune": generate},
        reset_to_zero=reset_to_zero,
        **options,
    )(kernel)
