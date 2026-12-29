"""
Check that a model obeys laws which hold for any energy, without using any labels.
"""

import copy
import warnings

import numpy as np
import torch

from ..graphs import GraphModule, IdxType
from ..graphs.gops import get_subgraph
from ..graphs.nodes.base import InputNode
from ..graphs.nodes.inputs import CellNode, PositionsNode, SpeciesNode


def check_up(energy, database, n_systems=20, rtol=1e-6, seed=0, quiet=False):
    """
    Check that an energy obeys laws which hold for any system, and warn for each one that is broken.

    The systems are changed in ways for which the change in energy is known:

    - ``rotate``, ``reflect``, ``translate``: move the whole system, with its cell.
    - ``renumber``: change the order of the atoms.
    - ``blanks``: put blank atoms between the real atoms.
    - ``batch``: evaluate the systems one at a time.
    - ``forces``: move all atoms a little. The change in energy is the integral of its gradient.
    - ``separate``: put two systems far apart. The energies add up. Only for open boundaries.
    - ``images``: move each atom by lattice vectors. Only with a cell.
    - ``supercell``: repeat the cell. The energy doubles. Only with a cell.

    The model is copied and evaluated in double precision, so that a broken law is not mistaken for roundoff.
    Passing does not show that a model is accurate. Models can also break a law on purpose. For instance,
    a long-ranged interaction between charged systems breaks ``separate``.

    :param energy: node for the energy of each system. It may depend on species, positions and cell.
    :param database: Database, or dictionary of arrays, with the inputs of the energy by ``db_name``.
     The training split is used if the database has been split.
    :param n_systems: number of systems to check, chosen at random
    :param rtol: errors are allowed to be this large compared to the largest energy,
     or for ``forces``, compared to the largest change in energy
    :param seed: seed for choosing and changing the systems
    :param quiet: if True, do not print the results
    :return: dictionary of the largest error for each law, in the units of the energy
    """
    energy = energy.main_output
    if energy.index_state is not IdxType.Systems:
        raise ValueError(
            f"The check-up needs an energy for each system, but {energy} has index state {energy.index_state}."
        )

    inputs = [n for n in get_subgraph([energy]) if isinstance(n, InputNode)]
    found = {kind: [n for n in inputs if isinstance(n, kind)] for kind in (SpeciesNode, PositionsNode, CellNode)}
    known = [n for nodes in found.values() for n in nodes]
    if (
        len(known) != len(inputs)
        or len(found[SpeciesNode]) != 1
        or len(found[PositionsNode]) != 1
        or len(found[CellNode]) > 1
    ):
        raise ValueError(
            f"The check-up needs an energy which depends only on species, positions, and possibly a cell, not on {inputs}."
        )

    model = copy.deepcopy(GraphModule(known, [energy])).double().eval().requires_grad_(False)
    device = next((t.device for t in [*model.parameters(), *model.buffers()]), torch.device("cpu"))

    if not isinstance(database, dict):
        database = database.splits["train"] if database.splits else database.arr_dict
    generator = torch.Generator().manual_seed(seed)
    arrays = [torch.as_tensor(database[n.db_name]) for n in known]
    chosen = torch.randperm(len(arrays[0]), generator=generator)[:n_systems]
    species, positions, *cell = [a[chosen].to(device) for a in arrays]
    positions, cell = positions.double(), cell[0].double().reshape(-1, 3, 3) if cell else None

    def compute(species, positions, cell=None):
        order = torch.sort((species == 0).long(), dim=1, stable=True).indices  # Blank atoms last
        return evaluate(reorder(species, order), reorder(positions, order), cell)

    def evaluate(*values):
        return model(*[v for v in values if v is not None])[0].reshape(len(values[0]))

    def reorder(array, order):
        return array.gather(1, order.reshape(*order.shape, *[1] * (array.ndim - 2)).expand(-1, -1, *array.shape[2:]))

    def random(*shape):
        return torch.randn(shape, generator=generator, dtype=torch.float64).to(device)

    def shuffled(columns):
        return torch.stack([torch.randperm(columns, generator=generator) for _ in species]).to(device)

    real = (species != 0).unsqueeze(2)
    extent = (positions * real).abs().max().clamp(min=1.0)
    reference = compute(species, positions, cell)
    errors = {}

    rotation = torch.linalg.qr(random(3, 3))[0]
    rotation = rotation * torch.linalg.det(rotation)  # Exclude reflections, which are checked separately
    for name, matrix in ("rotate", rotation), ("reflect", -torch.eye(3, dtype=torch.float64, device=device)):
        errors[name] = compute(species, positions @ matrix, None if cell is None else cell @ matrix) - reference

    errors["translate"] = compute(species, positions + 10 * extent * random(len(species), 1, 3), cell) - reference

    order = shuffled(species.shape[1])
    errors["renumber"] = compute(reorder(species, order), reorder(positions, order), cell) - reference

    order = shuffled(species.shape[1] + 3)
    padded = [torch.nn.functional.pad(species, (0, 3)), torch.nn.functional.pad(positions, (0, 0, 0, 3))]
    errors["blanks"] = evaluate(*[reorder(p, order) for p in padded], cell) - reference

    singles = [
        compute(species[i : i + 1], positions[i : i + 1], None if cell is None else cell[i : i + 1])
        for i in range(len(species))
    ]
    errors["batch"] = torch.cat(singles) - reference

    step = 1e-4 * extent * random(*positions.shape) * real
    work = torch.zeros_like(reference)
    for x, weight in zip(*np.polynomial.legendre.leggauss(8), strict=True):  # Integrate from -step to step
        moved = (positions + x * step).requires_grad_()
        (gradient,) = torch.autograd.grad(compute(species, moved, cell).sum(), moved)
        work += weight * (gradient * step).sum(dim=(1, 2))
    errors["forces"] = compute(species, positions + step, cell) - compute(species, positions - step, cell) - work

    if cell is None:
        far = torch.tensor([100.0, 0.0, 0.0], dtype=torch.float64, device=device) * extent
        both = torch.cat([species, species.roll(1, 0)], 1), torch.cat([positions, positions.roll(1, 0) + far], 1)
        errors["separate"] = compute(*both) - reference - reference.roll(1, 0)
    else:
        images = torch.randint(-2, 3, positions.shape, generator=generator).to(positions)
        errors["images"] = compute(species, positions + images @ cell, cell) - reference
        both = torch.cat([species, species], 1), torch.cat([positions, positions + cell[:, :1]], 1)
        double_cell = cell * torch.tensor([2.0, 1.0, 1.0], dtype=torch.float64, device=device).reshape(3, 1)
        errors["supercell"] = compute(*both, double_cell) - 2 * reference

    errors = {name: error.abs().max().item() for name, error in errors.items()}
    largest = reference.abs().max().item()
    allowed = dict.fromkeys(errors, rtol * largest)
    allowed["forces"] = rtol * work.abs().max().item() + 1e-12 * largest  # The second term is for roundoff
    broken = [name for name, error in errors.items() if not error <= allowed[name]]  # Also catches nan

    if not quiet:
        print(f"Check-up of {energy.name} on {len(species)} systems. Largest errors:")
        for name, error in errors.items():
            print(f"{name:>10}: {error:.1e} (allowed: {allowed[name]:.1e}){'  BROKEN' if name in broken else ''}")
    for name in broken:
        warnings.warn(
            f"{energy.name} does not obey '{name}': the energy is wrong by up to {errors[name]:.3g}.", stacklevel=2
        )

    return errors
