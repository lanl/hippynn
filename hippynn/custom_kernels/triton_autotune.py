"""Triton autotuning for the interaction and polynomial kernels."""

import inspect

import torch

from .._settings_setup import autotune_handler, settings

_triton_autotuners = []

# At 128 elements per thread, a single 64-lane wavefront can cover twice
# the area of a 32-lane warp. Try both orientations of the larger tiles.
WIDE_TILES = ((32, 256), (64, 128), (128, 64), (256, 32))


def autotune(configs, key, *, owners=None, reset_to_zero=()):
    """Like ``@triton.autotune``, but allow generating configurations on a cache miss.

    For a fixed list, as in the polynomial kernels, use triton's usual search.
    Otherwise ``configs(kernel, args, level, warp_size, small_grid)`` yields
    configurations, preferred one first. ``owners`` names a tensor with one
    row per atom or pair along the first grid axis. Triton checks its cache
    before pruning, so changing the tuning level or device does not change
    an existing choice until we call ``custom_kernels.clear_caches()``.
    """
    # We also import the list of tuners on systems without triton.
    import triton

    def decorate(fn):
        def generate_configs(_, nargs, **kwargs):
            args = {**nargs, **kwargs}
            rows = args[owners]
            props = torch.cuda.get_device_properties(rows.device)
            level = autotune_handler(settings.TRITON_AUTOTUNE)
            # With fewer than eight atoms or pairs per multiprocessor, try
            # smaller blocks so more programs can run in parallel. With
            # "full" we try these blocks regardless of batch size.
            small_grid = level == "moderate" and len(rows) < 8 * props.multi_processor_count
            choices = configs(tuner, args, level, props.warp_size, small_grid)
            # The preferred configuration comes first. With only one choice
            # triton compiles the kernel but doesn't time it.
            if level == "off":
                return [next(choices)]
            # Limiting the block sizes to the input dimensions can give duplicates.
            return list(dict.fromkeys(choices))

        if owners is None:
            tuner = triton.autotune(configs=configs, key=key, reset_to_zero=reset_to_zero)(fn)
        else:
            options = {"cache_results": True} if "cache_results" in inspect.signature(triton.autotune).parameters else {}
            tuner = triton.autotune(
                # Triton only calls early_config_prune if we give it at least two
                # configurations. generate_configs replaces both placeholders.
                configs=[triton.Config({}, num_warps=w) for w in (1, 2)],
                key=key,
                prune_configs_by={"early_config_prune": generate_configs},
                reset_to_zero=reset_to_zero,
                **options,
            )(fn)
        _triton_autotuners.append(tuner)
        return tuner

    return decorate
