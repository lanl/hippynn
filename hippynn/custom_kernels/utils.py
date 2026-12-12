"""

Utilities for the custom kernels, including pre-sorting the indices.

"""

import torch
import threading
from contextlib import contextmanager
import collections
from typing import List


def get_id_and_starts(key, output_size=None):
    """Return row ids and boundaries of a sorted key, keeping empty rows if output_size is given."""
    if output_size is not None:
        boundaries = torch.arange(output_size + 1, dtype=key.dtype, device=key.device)
        return boundaries[:-1], torch.searchsorted(key, boundaries)
    n_items = key.shape[0]
    if not n_items:
        return key, key.new_zeros(1, dtype=torch.long)
    key_diff = key[:-1] - key[1:]
    key_start = torch.nonzero(key_diff)[:, 0] + 1
    start = torch.zeros((1,), device=key.device, dtype=torch.long)
    end = n_items * torch.ones((1,), device=key.device, dtype=torch.long)
    key_start = torch.cat([start, key_start, end])
    key_ids = key[key_start[:-1]]
    return key_ids, key_start


def resort_pairs(key, others: List[torch.Tensor], output_size=None):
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
        # Try identity across the whole cache before any torch.equal can synchronize the GPU.
        for entry in entries:
            if entry.key is key and entry.output_size == output_size and entry.version == key._version:
                return entry

        # Compact row construction already synchronizes in nonzero, so comparing values
        # can save a sort. With dense row pointers a fresh sort is fully asynchronous.
        if output_size is None:
            for entry in entries:
                if entry.output_size is not None or entry.version != entry.key._version:
                    continue
                if entry.key.dtype == key.dtype and torch.equal(entry.key, key):
                    return entry
        return None

    @classmethod
    def lookup_key(cls, key, output_size):
        """Reuse a pair sort when possible, otherwise compute it without waiting for another thread."""
        global CACHE_LOCK_MISSES
        if key.is_inference():  # Inference tensors have no mutation counter, so never cache them.
            return cls(key, output_size)
        entries, lock = _CACHE_STORE[key.device]
        if not lock.acquire(blocking=False):
            CACHE_LOCK_MISSES += 1
            return cls(key, output_size)
        try:
            entry = cls.find(entries, key, output_size)
            if entry is None:
                # A regular key may first be sorted during inference. Store a permutation
                # that autograd can save if the same key is later used for training.
                with torch.inference_mode(False):
                    entry = cls(key, output_size)
                entries.append(entry)
            return entry
        finally:
            lock.release()


# An indexed contraction and its adjoints may sort three different maps.
N_CACHED_KEYS_PER_DEVICE = 4


def _make_cache():
    deque = collections.deque(maxlen=N_CACHED_KEYS_PER_DEVICE)
    lock = threading.Lock()
    return deque, lock


# Dict mapping device to key cache info
_CACHE_STORE = collections.defaultdict(_make_cache)


def clear_pair_cache():
    _CACHE_STORE.clear()


CACHE_LOCK_MISSES = 0


def csr_pointers_cached(key, output_size=None):
    """Return the stable pair permutation, row ids and row starts without gathering pair data.

    By default only occupied rows are represented. Pass output_size to include empty rows
    so that row i owns the pairs order[starts[i]:starts[i + 1]].
    """
    entry = _CacheEntry.lookup_key(key, output_size)
    return entry.argsort, entry.key_ids, entry.key_starts


def resort_pairs_cached(key, others, output_size=None):
    """Apply the cached pair permutation to the key and accompanying tensors."""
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
