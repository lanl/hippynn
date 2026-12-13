"""Triton autotuning for the interaction kernels."""

from functools import cache
import inspect

import torch
import triton

from .._settings_setup import autotune_handler, settings


def autotuner(kernel, device, key, candidates, reset_to_zero=()):
    """Build the candidate list only on a cache miss, using the actual kernel arguments.

    ``candidates(kernel, args, level, warp_size)`` yields triton.Config objects
    in order of preference. Its choices must depend only on the tuning key
    and the tensor dtypes, which triton adds to the key automatically.
    """
    # Triton doesn't include the device or our search level in its in-memory
    # key. Keep the results separate even when settings change between calls.
    return _autotuner(kernel, device, settings.TRITON_AUTOTUNE, key, candidates, reset_to_zero)


@cache
def _autotuner(kernel, device, level, key, candidates, reset_to_zero):
    level = autotune_handler(level)
    warp_size = torch.cuda.get_device_properties(device).warp_size

    def generate(configs, nargs, **kwargs):
        # Clipping blocks to the input dimensions can give duplicate tiles.
        # Keep the preferred one first: with a single choice Triton skips timing.
        choices = candidates(kernel, {**nargs, **kwargs}, level, warp_size)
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
