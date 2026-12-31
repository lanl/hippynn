
import torch

from .open import _PairIndexer

class FilterDistance(_PairIndexer):
    """
    Filters a list of tensors in pair_tensors by distance.
    pair_dist is first positional argument.

    FilterDistance subclasses _PairIndexer so that the
    FilterPairIndexers behave as regular PairIndexers. 
    """
    
    def forward(self, pair_dist, *pair_tensors):
        r_cut = self.dist_hard_max
        idx = torch.argwhere(pair_dist <= r_cut).squeeze(1)
        pair_tensors = pair_dist, *pair_tensors
        # Some pair finders have outputs which are not computed, and are None.
        return tuple(pl if pl is None else pl[idx] for pl in pair_tensors)

