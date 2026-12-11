"""

Utilities for the custom kernels, including pre-sorting the indices.

"""
import torch
import threading
from contextlib import contextmanager
from functools import lru_cache
import collections
from typing import List


def get_id_and_starts(key):
    n_items = key.shape[0]
    key_diff = key[:-1] - key[1:]
    key_start = torch.nonzero(key_diff)[:, 0] + 1
    start = torch.zeros((1,), device=key.device, dtype=torch.long)
    end = n_items * torch.ones((1,), device=key.device, dtype=torch.long)
    key_start = torch.cat([start, key_start, end])
    key_ids = key[key_start[:-1]]
    return key_ids, key_start


def resort_pairs(key, others: List[torch.Tensor]):
    keysort, argsort = torch.sort(key)
    others = [o[argsort] for o in others]
    key_ids, key_starts = get_id_and_starts(keysort)
    return argsort, key_ids, key_starts, keysort, others


class _CacheEntry:
    def __init__(self, key, cache):
        # Cache key is stored this way because sometimes
        # pytorch 'resurrects' a Tensor from C++ to pytorch
        # during an autograd calculation as a completely
        # new pyobject, so id(key) is not a completely safe way
        # to know if it's the same tensor.
        # This effect seems to go away when tensor is cached
        # (possibly because the pyobject is not garbage collected)
        # But can we do better to ensure we have the exact same data
        # as in the previous cache?
        # This could pose a problem if, for example,
        # we wrote new pairs in-place during MD and there
        # happened to be the same number with a different structure.
        # Explicitly checking that the key is exactly equal
        # is problematic because it requires device synchronization
        # in order to proceed in the interpreter.
        self.cache_key = key.data_ptr(), key.shape[0], key.device
        self.key = key
        self.cache = cache
        self.computed = False

    def __eq__(self, other):
        if not isinstance(other, type(self)):
            return False
        if self.key is other.key:
            return True
        if self.cache_key == other.cache_key:
            # For now raise an error since this feature is experimental.
            # Most of the benefits seem to work from the `is` check.
            if not torch.equal(self.key, other.key):
                raise RuntimeError("Caching by key does not work! Please raise an issue.")
            return True
        return False

    def find(self):
        if self in self.cache:
            other = self.cache[self.cache.index(self)]
            return other
        for other in self.cache:
            # Expensive, but not as expensive as sorting + nonzero,
            # which is also a blocking operation.
            # Note that pytorch is smart enough not to generate
            # a blocking call unless the actual memory needs to be
            # checked, i.e. it will skip if arrays have different sizes.
            if torch.equal(self.key, other.key):
                return other
        else:
            return self

    def compute_and_store(self):
        if self.computed:
            # This shouldn't happen! The guard is here because
            # this code path could activate if someone calls this class in the
            # wrong way from outside the clss.
            raise RuntimeError("A key that was marked computed was asked to be re-computed.")
        keysort, argsort = torch.sort(self.key)
        key_ids, key_starts = get_id_and_starts(keysort)
        self.argsort = argsort
        self.key_ids = key_ids
        self.key_starts = key_starts
        self.computed = True
        self.cache.append(self)

    def retrieve(self, others):
        keysort = self.key[self.argsort]
        others = [o[self.argsort] for o in others]
        return self.argsort, self.key_ids, self.key_starts, keysort, others

    @classmethod
    def lookup_key(cls, key, cache):
        entry = cls(key, cache)
        return entry.find()


N_CACHED_KEYS_PER_DEVICE = 2


def _make_cache():
    deque = collections.deque(maxlen=N_CACHED_KEYS_PER_DEVICE)
    lock = threading.Lock()
    return deque, lock


# Dict mapping device to key cache info
_CACHE_STORE = collections.defaultdict(_make_cache)


def _pair_csr(key, output_size, version):
    # Unlike get_id_and_starts, include isolated and trailing rows and avoid a nonzero sync.
    sorted_key, permutation = torch.sort(key, stable=True)
    boundaries = torch.arange(output_size + 1, dtype=key.dtype, device=key.device)
    return torch.searchsorted(sorted_key, boundaries), permutation


# One contraction and its adjoints can use three different owner maps.
_cached_pair_csr = lru_cache(maxsize=4)(_pair_csr)


def cached_csr(key, output_size):
    """Stable pair permutation and row boundaries, keyed by tensor identity, size and mutation version."""
    if key.is_inference():  # Inference tensors have no version counter.
        return _pair_csr(key, output_size, None)
    return _cached_pair_csr(key, output_size, key._version)


def clear_pair_cache():
    _CACHE_STORE.clear()
    _cached_pair_csr.cache_clear()


CACHE_LOCK_MISSES = 0


def resort_pairs_cached(key, others):
    global CACHE_LOCK_MISSES
    deque, lock = _CACHE_STORE[key.device]
    got_lock = lock.acquire(blocking=False)
    if got_lock:
        entry = _CacheEntry.lookup_key(key, deque)
        if not entry.computed:
            entry.compute_and_store()
        lock.release()
        return entry.retrieve(others)
    CACHE_LOCK_MISSES += 1
    return resort_pairs(key, others)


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
