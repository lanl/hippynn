import json

import numpy as np
import pytest
from hippynn.databases import load_database


def check_loaded_molecules(path, expected_class, **kwargs):
    """The database has a default name for each variable, and can be split, used, and restarted."""
    database = load_database(path, num_workers=0, test_size=1, valid_size=1, **kwargs)
    assert type(database) is expected_class
    for db in database, database.restarter.attempt_restart():
        batches = [batch for split in db.splits for batch in db.make_generator(split, "eval", 1)]
        assert len(batches) == 4
        for positions, species, energy, forces in batches:
            assert positions.shape == forces.shape == (1, 8, 3)
            # The energy was set to the number of atoms.
            assert energy.item() == (species > 0).sum().item()


@pytest.mark.parametrize("extension", ["db", "extxyz", "json", "traj"])
def test_load_database_ase(tmp_path, extension):
    pytest.importorskip("ase")
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write
    from hippynn.databases import AseDatabase

    configurations = []
    for n_atoms in 4, 6, 7, 8:
        atoms = Atoms(numbers=[1] * n_atoms, positions=np.random.rand(n_atoms, 3))
        atoms.calc = SinglePointCalculator(atoms, energy=float(n_atoms), forces=np.random.rand(n_atoms, 3))
        configurations.append(atoms)

    write(tmp_path / f"all.{extension}", configurations)
    check_loaded_molecules(tmp_path / f"all.{extension}", AseDatabase)

    if extension != "json":  # In a directory, these are SNAP files.
        directory = tmp_path / "directory"
        directory.mkdir()
        write(directory / f"a.{extension}", configurations[:3])
        write(directory / f"b.{extension}", configurations[3:])
        check_loaded_molecules(directory, AseDatabase)


def test_load_database_snap(tmp_path):
    pytest.importorskip("ase")
    from hippynn.databases import SNAPDirectoryDatabase

    (tmp_path / "group").mkdir()
    for n_atoms in 4, 6, 7, 8:
        data = dict(
            NumAtoms=n_atoms,
            AtomTypes=["H"] * n_atoms,
            Energy=float(n_atoms),
            Forces=np.random.rand(n_atoms, 3).tolist(),
            Positions=np.random.rand(n_atoms, 3).tolist(),
            Lattice=np.eye(3).tolist(),
        )
        (tmp_path / "group" / f"{n_atoms}.json").write_text("# comment\n" + json.dumps({"Dataset": {"Data": [data]}}))
    check_loaded_molecules(tmp_path, SNAPDirectoryDatabase)
    check_loaded_molecules(tmp_path, SNAPDirectoryDatabase, files=[f"group/{n}.json" for n in (4, 6, 7, 8)])
