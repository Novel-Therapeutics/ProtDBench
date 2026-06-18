"""Shared fixtures for the ProtDBench test suite.

These tests cover the pure, dependency-light helper functions (no GPU / no
external structure-prediction tools), so they run fast in CI on CPU.

Note: ``protdbench/tools/__init__.py`` eagerly imports torch (via the Protenix
filter), so importing ``protdbench.tools.biopython_utils`` the normal way pulls
in the full GPU stack. Since ``biopython_utils`` has no internal package
dependencies, we load it standalone by file path to keep the suite lightweight.
(Making those package imports lazy would let the helpers be imported on their
own — a reasonable follow-up, kept out of this test-only change.)
"""
import importlib.util
import os

import pytest
from Bio.PDB import PDBIO
from Bio.PDB.Structure import Structure
from Bio.PDB.Model import Model
from Bio.PDB.Chain import Chain
from Bio.PDB.Residue import Residue
from Bio.PDB.Atom import Atom

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_module_by_path(name, relpath):
    path = os.path.join(REPO_ROOT, relpath)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def bu():
    """The ``biopython_utils`` module, loaded standalone (no torch)."""
    return _load_module_by_path(
        "pdb_biopython_utils", "protdbench/tools/biopython_utils.py"
    )


def _build_pdb(path, chains):
    """Write a minimal PDB.

    ``chains`` maps chain_id -> list of (resseq, resname, [(atom_name, (x,y,z))]).
    """
    structure = Structure("s")
    model = Model(0)
    structure.add(model)
    serial = 0
    for chain_id, residues in chains.items():
        chain = Chain(chain_id)
        model.add(chain)
        for resseq, resname, atoms in residues:
            res = Residue((" ", resseq, " "), resname, "")
            for atom_name, coord in atoms:
                serial += 1
                res.add(
                    Atom(atom_name, coord, 0.0, 1.0, " ", atom_name, serial,
                         element=atom_name[0])
                )
            chain.add(res)
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(path))
    return str(path)


@pytest.fixture()
def clean_pdb(tmp_path):
    """Single chain, CAs spaced ~3.8 A apart -> no clashes."""
    residues = [(i + 1, "ALA", [("CA", (3.8 * i, 0.0, 0.0))]) for i in range(5)]
    return _build_pdb(tmp_path / "clean.pdb", {"A": residues})


@pytest.fixture()
def clashing_pdb(tmp_path):
    """Non-adjacent residues 1 and 3 with CAs 2.0 A apart -> one CA clash."""
    residues = [
        (1, "ALA", [("CA", (0.0, 0.0, 0.0))]),
        (2, "ALA", [("CA", (10.0, 0.0, 0.0))]),     # far, adjacency aside
        (3, "ALA", [("CA", (2.0, 0.0, 0.0))]),       # 2.0 A from res 1, non-adjacent
    ]
    return _build_pdb(tmp_path / "clash.pdb", {"A": residues})


@pytest.fixture()
def two_chain_complex(tmp_path):
    """Target chain A + binder chain B with a known single interface contact.

    Binder residue 1 (GLY) sits ~3 A from chain A (a contact at 4 A cutoff);
    binder residue 2 (LEU) is ~20 A away (not a contact).
    """
    chain_a = [(1, "ALA", [("CA", (0.0, 0.0, 0.0))])]
    chain_b = [
        (1, "GLY", [("CA", (3.0, 0.0, 0.0))]),
        (2, "LEU", [("CA", (20.0, 0.0, 0.0))]),
    ]
    return _build_pdb(tmp_path / "complex.pdb", {"A": chain_a, "B": chain_b})
