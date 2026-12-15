"""Registration and shared pruning rules for the triton kernels."""

import torch

from .._settings_setup import autotune_handler, settings

BLOCK_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256)

_triton_autotuners = []


def register_autotuner(tuner):
    """Keep track of a triton autotuner for cache clearing and cleanup after an OOM."""
    _triton_autotuners.append(tuner)
    return tuner


def tuning_parameters(rows):
    """Read the tuning level and device properties on a triton cache miss.

    ``rows`` has one entry per atom or pair along the first grid axis. With
    fewer than eight rows per multiprocessor, try smaller blocks so more
    programs can run in parallel. With "full" we try these blocks regardless
    of batch size.
    """
    props = torch.cuda.get_device_properties(rows.device)
    level = autotune_handler(settings.TRITON_AUTOTUNE)
    small_grid = len(rows) < 8 * props.multi_processor_count
    return level, props.warp_size, small_grid


def env_short_list(tiles, sens, feat, budget, level):
    """Fit the preferred (sensitivity block, feature block, warps) to the layer.

    For "off" keep only the first tile that fits the per-warp budget. Triton
    compiles the kernel without benchmarking when we return a single choice.
    """
    choices = set()
    for s, f, w in tiles:
        s, f = min(s, sens), min(f, feat)
        if s * f <= budget * w:
            choices.add((s, f, w))
            if level == "off":
                break
    return choices
