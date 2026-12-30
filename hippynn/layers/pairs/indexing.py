"""
Layers for pair finding
"""
import torch

from ...custom_kernels.utils import get_id_and_starts
from .open import _PairIndexer
from .periodic import filter_pairs


class ExternalNeighbors(_PairIndexer):
    """
    module for ASE-like neighbors list fed into the graph
    """

    def forward(self, coordinates, real_atoms, shifts, cell, pair_first, pair_second):
        if (coordinates.ndim > 3) or (coordinates.ndim == 3 and coordinates.shape[0] != 1):
            raise ValueError(f"coordinates must have (n,3) or (1,n,3) but has shape {coordinates.shape}")
        if coordinates.ndim == 3:
            coordinates = coordinates.squeeze(0)
        if (cell.ndim > 3) or (cell.ndim == 3 and cell.shape[0] != 1):
            raise ValueError(f"cell must have (3,3) or (1,3,3) but has shape {cell.shape}")
        if cell.ndim == 3:
            cell = cell.squeeze(0)
            
        atom_coordinates = coordinates[real_atoms]
        paircoord = atom_coordinates[pair_first] - atom_coordinates[pair_second] - shifts.to(cell.dtype) @ cell
        distflat = paircoord.norm(dim=1)
        # We filter the lists to only send forward relevant pairs (those with distance under cutoff), improving performance.   
        return filter_pairs(self.dist_hard_max, distflat, pair_first, pair_second, paircoord)


class PairReIndexer(torch.nn.Module):
    def forward(self, sysatomatom_thing, system_index, atom_index, pair_first, pair_second):

        system_pair_index = system_index[pair_first]
        absolute_first = atom_index[pair_first]
        absolute_second = atom_index[pair_second]
        out = sysatomatom_thing[system_pair_index, absolute_first, absolute_second]
        if out.ndimension() == 1:
            out = out.unsqueeze(1)
        return out


class PairDeIndexer(torch.nn.Module):
    """
    Convert values of pairs to the padded form, which has one place for each two atoms of a system.

    In a periodic system, several images of a pair can share a place. The value of the nearest image is kept.
    """

    def forward(self, features, system_index, atom_index, n_systems, n_atoms_max, pair_first, pair_second, pair_dist):
        if features.ndimension() == 1:
            features = features.unsqueeze(-1)

        # Find the nearest pair of each place explicitly. Assigning several values to one place has no defined order.
        n_pairs = len(pair_dist)
        order = torch.argsort(pair_dist, stable=True)
        place = (system_index[pair_first] * n_atoms_max + atom_index[pair_first]) * n_atoms_max + atom_index[pair_second]
        nearest = torch.full((n_systems * n_atoms_max**2,), n_pairs, device=place.device)
        nearest.scatter_reduce_(0, place[order], torch.arange(n_pairs, device=place.device), "amin")
        has_pair = nearest < n_pairs

        result = torch.zeros(len(nearest), *features.shape[1:], device=features.device, dtype=features.dtype)
        result[has_pair] = features[order[nearest[has_pair]]]
        return result.reshape(n_systems, n_atoms_max, n_atoms_max, *features.shape[1:])


class MolPairSummer(torch.nn.Module):
    def forward(self, pairfeatures, system_index, n_systems, pair_first):
        pair_mol = system_index[pair_first]
        out_shape = (n_systems, *pairfeatures.shape[1:])
        result = torch.zeros(out_shape, device=pairfeatures.device, dtype=pairfeatures.dtype)
        result.index_add_(0, pair_mol, pairfeatures)
        return result


def count_repeated_pairs(pair_first, pair_second):
    """
    Number the images of each pair of atoms.

    :param pair_first: index of the first atom of each pair
    :param pair_second: index of the second atom of each pair
    :return: for each pair, the number of earlier entries with the same two atoms
    """
    _, pair_index, counts = torch.unique(torch.stack([pair_first, pair_second]), dim=1, return_inverse=True, return_counts=True)
    order = torch.argsort(pair_index, stable=True)
    starts = torch.cumsum(counts, dim=0) - counts
    image_index = torch.empty_like(pair_index)
    image_index[order] = torch.arange(len(pair_index), device=pair_index.device) - starts[pair_index[order]]
    return image_index


class PairCacher(torch.nn.Module):
    def __init__(self, n_images=1):
        super().__init__()
        self.set_images(n_images=n_images)

    def set_images(self, n_images):
        self.n_images = n_images

    def forward(
        self, pair_first, pair_second, cell_offsets, offset_index, real_atoms, system_index, n_systems, n_atoms_max
    ):
        # Set up absolute indices
        abs_atoms = real_atoms % n_atoms_max
        pfabs = abs_atoms[pair_first]
        psabs = abs_atoms[pair_second]
        mol = system_index[pair_first]

        n_offsets = (2 * self.n_images + 1) ** 3

        if offset_index is None:
            offset_index = count_repeated_pairs(pair_first, pair_second)

        # Reorder the indices
        order = offset_index + n_offsets * (psabs + n_atoms_max * (pfabs + n_atoms_max * mol))
        order = torch.argsort(order)
        mol = mol[order]
        pfabs = pfabs[order]
        psabs = psabs[order]
        offset_index = offset_index[order]
        cell_offsets = cell_offsets[order]

        # Create sparse tensor
        indices = torch.stack([mol, pfabs, psabs, offset_index], dim=0)
        values = cell_offsets
        size = (n_systems, n_atoms_max, n_atoms_max, n_offsets, 3)
        s = torch.sparse_coo_tensor(
            indices=indices, values=values, size=size, dtype=torch.int, device=pair_first.device, check_invariants=True
        )
        s = s.coalesce()
        return s


class PairUncacher(torch.nn.Module):
    def __init__(self, n_images=1, dist_hard_max=None):
        super().__init__()
        self.dist_hard_max = dist_hard_max
        self.set_images(n_images=n_images)

    def set_images(self, n_images):
        self.n_images = n_images

    def forward(self, sparse, coordinates, cell, real_atoms, inv_real_atoms, n_atoms_max, n_systems):

        if not sparse.is_sparse:
            sparse = sparse.to_sparse(sparse_dim=4)
        sparse = sparse.coalesce()
        index = sparse.indices()
        values = sparse.values()

        mol, pfabs, psabs, offset_index = index.unbind(0)
        pfb = pfabs + mol * n_atoms_max
        psb = psabs + mol * n_atoms_max
        cell_offsets = values

        pair_first = inv_real_atoms[pfb]
        pair_second = inv_real_atoms[psb]

        atom_coordinates = coordinates.reshape(n_systems * n_atoms_max, 3)[real_atoms]
        offsets = torch.bmm(cell_offsets.to(cell.dtype).unsqueeze(1), cell[mol]).squeeze(1)

        paircoord = atom_coordinates[pair_first] - atom_coordinates[pair_second] + offsets

        distflat = paircoord.norm(dim=1)

        return distflat, pair_first, pair_second, paircoord, cell_offsets, offset_index


def padded_neighlist(pair_first, pair_second, pair_coord, atom_array):
    """
    Convert from index list pair_first, pair_second
    to index list of `jlist`
    where jlist has shape (n_atoms, n_neigh_max).
    jlists consists of index of atom neighbors for each atom i,
    and is padded with values of -1.
    """

    # Scalar sizes required
    n_atoms = atom_array.shape[0]

    if pair_first.shape[0] == 0:  # empty neighbors list
        dev = pair_coord.device
        rijlist_pad = pair_coord.reshape(n_atoms, 0, 3)
        jlist_pad = torch.empty((n_atoms, 0), device=dev, dtype=torch.int64)
        return jlist_pad, rijlist_pad

    with torch.no_grad():
        # Sorting pair list
        # Note, this isn't quite what resort_pairs does,
        # because resort_pairs only sorts on the first index
        # Note: The index is given so that the index functions
        # as a base-n_atoms representation of the pair of indices as a scalar number.
        # todo: possibly, just ensure a good sorting order for all pair finders.
        # todo: possibly, include cell offset information.
        # then this could be used to cache pairs without sparse tensors.
        # For more than about 45,000 atoms the sort key can overflow int32.
        ind = n_atoms * pair_first.long() + pair_second
        sort = torch.argsort(ind)
        ilist = pair_first[sort]
        jlist = pair_second[sort]

        # Dense row pointers include isolated atoms. Subtract each atom's first
        # pair position to get the column of each neighbor in the padded list.
        _, istart = get_id_and_starts(ilist, n_atoms)
        jrellist = torch.arange(len(jlist), device=jlist.device) - istart[ilist]
        nneigh_max = torch.diff(istart).max().item()

        # Build Padded neighbor list and padded rij
        jlist_pad = -torch.ones(n_atoms, nneigh_max, dtype=ilist.dtype, device=ilist.device)
        jlist_pad[ilist, jrellist] = jlist

    rijlist_pad = torch.zeros(n_atoms, nneigh_max, 3, dtype=pair_coord.dtype, device=pair_coord.device)
    rijlist_pad[ilist, jrellist] = pair_coord[sort]

    return jlist_pad, rijlist_pad


class PaddedNeighModule(torch.nn.Module):
    def forward(self, pair_first, pair_second, pair_coord, atom_array):
        return padded_neighlist(pair_first, pair_second, pair_coord, atom_array)
