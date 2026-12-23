"""

Utilities for the custom kernels, including pre-sorting the indices.

"""

import torch
import threading
from contextlib import contextmanager
import collections
from typing import List

from .._settings_setup import autotune_handler, settings


def get_id_and_starts(key, output_size):
    """
    Finds the first pair for each atom in a sorted list of pairs.

    :param key: (n_pairs,) sorted index tensor, e.g. pair_first
    :param output_size: number of atoms, including atoms with no neighbors
    :return: atom indices (output_size,) and starting indices (output_size + 1,)
    """
    # For an atom with no neighbors, two consecutive starting indices are equal.
    # Unlike using nonzero to find just the atoms with neighbors, we know the size
    # of the result ahead of time and don't have to synchronize the GPU. So there
    # is no need to sort by the second atom until we get to the backwards pass.
    boundaries = torch.arange(output_size + 1, dtype=key.dtype, device=key.device)
    return boundaries[:-1], torch.searchsorted(key, boundaries)


def resort_pairs(key, others: List[torch.Tensor], output_size):
    keysort, argsort = torch.sort(key, stable=True)
    others = [o[argsort] for o in others]
    key_ids, key_starts = get_id_and_starts(keysort, output_size)
    return argsort, key_ids, key_starts, keysort, others


class _CacheEntry:
    def __init__(self, key, output_size):
        # Sometimes pytorch 'resurrects' a Tensor from C++ during autograd as a new
        # Python object. Keep the original tensor alive rather than caching id(key).
        # The version also matters: during MD we could write new pairs in-place
        # with the same number of pairs but a different neighbor structure.
        self.key = key
        self.version = None if key.is_inference() else key._version
        self.output_size = output_size
        keysort, self.argsort = torch.sort(key, stable=True)
        self.key_ids, self.key_starts = get_id_and_starts(keysort, output_size)

    @staticmethod
    def find(entries, key, output_size):
        # Comparing two tensors with torch.equal would synchronize the GPU,
        # whereas sorting the pairs again does not.
        for entry in entries:
            if entry.key is key and entry.output_size == output_size and entry.version == key._version:
                return entry
        return None

    @classmethod
    def lookup_key(cls, key, output_size):
        """Looks up the pair indices in the cache. If the cache is busy we just sort the pairs again."""
        global CACHE_LOCK_MISSES
        if key.is_inference():  # Inference tensors have no version counter to check for in-place changes.
            return cls(key, output_size)
        # Sorting is asynchronous. Only reuse the result on the stream that sorted
        # the pairs. The CUDA stream already identifies its device.
        cache_key = torch.cuda.current_stream(key.device) if key.is_cuda else key.device
        if key.is_cuda and cache_key.is_capturing():  # cache_key is the CUDA stream.
            # Record the sort itself, since the pairs may change between graph replays.
            return cls(key, output_size)
        entries, lock = _CACHE_STORE[cache_key]
        if not lock.acquire(blocking=False):
            CACHE_LOCK_MISSES += 1
            return cls(key, output_size)
        try:
            entry = cls.find(entries, key, output_size)
            if entry is None:
                # We might first sort an ordinary tensor inside torch.inference_mode().
                # Don't cache an inference tensor for the permutation, since autograd
                # may need to save it for a backwards pass later on.
                with torch.inference_mode(False):
                    entry = cls(key, output_size)
                entries.append(entry)
            return entry
        finally:
            lock.release()


# For envsum we sort by pair_first and for featsum by pair_second.
# In general indexmul and its backwards passes can use three index tensors.
N_CACHED_KEYS_PER_STREAM = 4


def _make_cache():
    deque = collections.deque(maxlen=N_CACHED_KEYS_PER_STREAM)
    lock = threading.Lock()
    return deque, lock


# One cache per CUDA stream, or per device for non-CUDA tensors.
_CACHE_STORE = collections.defaultdict(_make_cache)


def clear_pair_cache():
    _CACHE_STORE.clear()


CACHE_LOCK_MISSES = 0


def csr_pointers_cached(key, output_size):
    """
    Finds the pairs for each atom without rearranging the sensitivities or features.

    For atom i the pair indices are ``order[starts[i]:starts[i + 1]]``, in the
    same order as in the original pair list.

    :param key: (n_pairs,) index tensor, e.g. pair_first or pair_second
    :param output_size: number of output rows, including atoms with no neighbors
    :return: permutation order, atom indices and starting indices as in :func:`get_id_and_starts`
    """
    entry = _CacheEntry.lookup_key(key, output_size)
    return entry.argsort, entry.key_ids, entry.key_starts


def resort_pairs_cached(key, others, output_size):
    """
    Sorts the pairs according to key, using :func:`csr_pointers_cached` so that we
    can reuse the same permutation in successive interaction layers.

    :param key: (n_pairs,) index tensor, e.g. pair_first or pair_second
    :param others: list of tensors to sort in the same order as key
    :param output_size: number of atoms, including atoms with no neighbors
    :return: permutation, atom indices, starting indices, sorted key and list of sorted tensors
    """
    order, key_ids, key_starts = csr_pointers_cached(key, output_size)
    return order, key_ids, key_starts, key[order], [o[order] for o in others]


_DEVICE_CONTEXT_LOCK = threading.Lock()
_DEVICE_TIMEOUT = 30  # if custom kernels have locked for 30s, throw an error


@contextmanager
def _lock_device(tensor):
    """
    This function locks the torch.cuda.device, which affects how
    triton and cupy try to launch their kernels.
    :param tensor:
    :return:
    """

    acquired = _DEVICE_CONTEXT_LOCK.acquire(timeout=_DEVICE_TIMEOUT)

    if not acquired:
        raise TimeoutError(f"Custom kernel device-lock appears deadlocked. (exceeded timeout {_DEVICE_TIMEOUT}s)")
    try:
        # Developer note: device_of is safe to CPU tensors, but torch.cuda.device is not!
        with torch.cuda.device_of(tensor):
            yield
    finally:
        _DEVICE_CONTEXT_LOCK.release()


BLOCK_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256)

_triton_autotuners = []


def register_autotuner(tuner):
    """Keep track of a triton autotuner for cache clearing and cleanup after an OOM."""
    _triton_autotuners.append(tuner)
    return tuner


def tuning_parameters(rows):
    """Common inputs to the pruning rules for envsum, tensor_envsum and indexmul."""
    # Read the settings and device properties when triton prunes its configurations.
    # At import time we don't know which GPU will run the calculation, and on a
    # cache hit triton already knows which configuration to use.
    props = torch.cuda.get_device_properties(rows.device)
    level = autotune_handler(settings.TRITON_AUTOTUNE)
    # Try smaller tiles below 2048 atoms or pairs. Use the same count bucket
    # as the tuning key so every batch in a bucket gets the same choices.
    count_bucket = len(rows).bit_length() // 4
    small_grid = count_bucket < 3
    return level, props.warp_size, small_grid
