"""Triton autotuning for the interaction and polynomial kernels."""

from functools import cache
import inspect

import torch
import triton

from .._settings_setup import autotune_handler, settings

# At 128 elements per thread, a single 64-lane wavefront can cover twice
# the area of a 32-lane warp. Try both orientations of the larger tiles.
WIDE_TILES = ((32, 256), (64, 128), (128, 64), (256, 32))


def autotune(configs, key, *, owners=None, reset_to_zero=()):
    """Like ``@triton.autotune``, but allow generating configurations at launch time.

    For a fixed list of configurations, as in the polynomial kernels, we use
    triton's autotuner directly. For a generator, supply ``owners``, the name
    of a tensor argument with one row per atom or pair we compute a result for.
    We use it to find the device and distinguish small grids.

    ``configs(kernel, args, level, warp_size, small_grid)`` yields triton.Config
    objects, preferred configuration first. Within each device, level and grid
    size class, the choices must depend only on the arguments named in ``key``
    and the tensor dtypes, which triton adds to the key.
    """
    return lambda fn: _Autotuner(fn, configs, key, owners, reset_to_zero)


class _Autotuner(triton.KernelInterface):
    def __init__(self, fn, configs, key, owners, reset_to_zero):
        self.fn = fn
        self.configs = configs
        self.key = key
        self.owners = owners
        self.reset_to_zero = reset_to_zero
        if owners is None:
            self.tuner = triton.autotune(configs=configs, key=key, reset_to_zero=reset_to_zero)(fn)
        else:
            self.owner_index = fn.arg_names.index(owners)

    def run(self, *args, **kwargs):
        if self.owners is None:
            tuner = self.tuner
        else:
            owners = kwargs[self.owners] if self.owners in kwargs else args[self.owner_index]
            device = owners.device
            level = autotune_handler(settings.TRITON_AUTOTUNE)

            # We need at least one triton program per atom (or pair) in the output.
            # With "moderate", if there are fewer than eight such atoms or pairs per
            # multiprocessor, we also try smaller blocks so more programs can run in
            # parallel. With "full" we try these blocks regardless of batch size.
            small_grid = (
                level == "moderate" and len(owners) < 8 * torch.cuda.get_device_properties(device).multi_processor_count
            )
            tuner = self._build_autotuner(device, level, small_grid)

        try:
            return tuner.run(*args, **kwargs)
        finally:
            # As of Dec 2026, Triton 3.9 clears the arguments only on success.
            # If a launch fails, don't keep its tensors alive in the cached
            # autotuner while we try another sum.
            tuner.nargs = None

    # Triton checks its cache before calling early_config_prune. The device,
    # tuning level and grid size class aren't part of triton's key, so we keep
    # a separate autotuner for each combination. Grouping grids by size
    # avoids repeating the timings for every change in batch size.
    @cache
    def _build_autotuner(self, device, level, small_grid):
        warp_size = torch.cuda.get_device_properties(device).warp_size

        def generate_configs(configs, nargs, **kwargs):
            # Each kernel gives us the configurations for "fast" first, starting
            # with our best guess for the given sizes and layout of the inputs.
            # For "off" we give triton just this one configuration. It still has
            # to compile the kernel, but doesn't time it. We may still time premix
            # and postmix separately if INTERACTION_SCHEDULE is "auto".
            choices = self.configs(self, {**nargs, **kwargs}, level, warp_size, small_grid)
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
            key=self.key,
            prune_configs_by={"early_config_prune": generate_configs},
            reset_to_zero=self.reset_to_zero,
            **options,
        )(self.fn)
