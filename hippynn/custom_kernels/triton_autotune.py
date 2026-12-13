"""Triton autotuning for the interaction kernels."""

from functools import cache
import inspect

import torch
import triton

from .._settings_setup import autotune_handler, settings

# At 128 elements per thread, a single 64-lane wavefront can cover twice
# the area of a 32-lane warp. Try both orientations of the larger tiles.
WIDE_TILES = ((32, 256), (64, 128), (128, 64), (256, 32))


def launch(kernel, grid, *args, **kwargs):
    try:
        return kernel[grid](*args, **kwargs)
    finally:
        # As of Dec 2026, Triton 3.9 clears the arguments only on success.
        # If a launch fails, don't keep its tensors alive in the cached
        # autotuner while we try another sum.
        kernel.nargs = None


def get_autotuner(kernel, device, key, candidates, *, owners, reset_to_zero=()):
    """Select the autotuner for this device, tuning level and grid size class.

    ``owners`` is the number of atoms or pairs in the output.
    """
    level = autotune_handler(settings.TRITON_AUTOTUNE)

    # We need at least one triton program per atom (or pair) in the output.
    # With "moderate", if there are fewer than eight such atoms or pairs per
    # multiprocessor, we also try smaller blocks so more programs can run in
    # parallel. With "full" we try these blocks regardless of batch size.
    small_grid = level == "moderate" and owners < 8 * torch.cuda.get_device_properties(device).multi_processor_count

    # Triton checks its cache before calling early_config_prune. The device,
    # tuning level and grid size class aren't part of triton's key, so we keep
    # a separate autotuner for each combination. Grouping grids by size
    # avoids repeating the timings for every change in batch size.
    return _build_autotuner(kernel, device, level, key, candidates, small_grid, reset_to_zero)


@cache
def _build_autotuner(kernel, device, level, key, candidates, small_grid, reset_to_zero):
    """Build a triton autotuner that generates configurations only on a cache miss.

    Within this autotuner, candidates must depend only on the arguments named
    in ``key`` and the tensor dtypes, which triton adds to the key.
    """
    warp_size = torch.cuda.get_device_properties(device).warp_size

    def generate_configs(configs, nargs, **kwargs):
        # Each kernel gives us the configurations for "fast" first, starting
        # with our best guess for the given sizes and layout of the inputs.
        # For "off" we give triton just this one configuration. It still has
        # to compile the kernel, but doesn't time it. We may still time premix
        # and postmix separately if INTERACTION_SCHEDULE is "auto".
        choices = candidates(kernel, {**nargs, **kwargs}, level, warp_size, small_grid)
        if level == "off":
            return [next(choices)]
        # Limiting the block sizes to the input dimensions can give duplicates.
        return list(dict.fromkeys(choices))

    # Recent versions of triton can save the timings as well as the compiled
    # kernels to disk, so we can reuse them in subsequent runs.
    options = {"cache_results": True} if "cache_results" in inspect.signature(triton.autotune).parameters else {}
    return triton.autotune(
        # Triton only calls early_config_prune if we give it at least two
        # configurations. generate_configs replaces both placeholders.
        configs=[triton.Config({}, num_warps=w) for w in (1, 2)],
        key=key,
        prune_configs_by={"early_config_prune": generate_configs},
        reset_to_zero=reset_to_zero,
        **options,
    )(kernel)
