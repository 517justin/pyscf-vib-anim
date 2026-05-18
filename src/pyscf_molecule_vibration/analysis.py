"""Frequency and normal mode analysis from PySCF Hessians."""

from __future__ import annotations

import numpy as np

from .calculator import CalculationSettings, atoms_to_pyscf_mol, make_rks
from .constants import AMU_TO_KG, BOHR_TO_ANG, C_LIGHT_CM_S, HARTREE_TO_J


def optimize_atoms(atoms, settings: CalculationSettings, backend: str = "cpu", fmax: float = 0.01, steps: int = 80, logfile: str | None = None):
    """Optimize an ASE Atoms object through the local PySCF ASE calculator."""

    from ase.optimize import BFGS

    from .calculator import make_ase_calculator

    atoms = atoms.copy()
    atoms.calc = make_ase_calculator(settings, backend=backend)
    optimizer = BFGS(atoms, logfile=logfile)
    optimizer.run(fmax=fmax, steps=steps)
    return atoms


def compute_hessian(atoms, settings: CalculationSettings, backend: str = "cpu"):
    """Compute a PySCF analytic RKS Hessian in Hartree/Bohr^2."""

    mol = atoms_to_pyscf_mol(atoms, settings)
    mf = make_rks(mol, settings, backend=backend)
    mf.kernel()

    if backend == "gpu":
        from gpu4pyscf.hessian import rks as rks_hessian
    else:
        from pyscf.hessian import rks as rks_hessian

    return rks_hessian.Hessian(mf).kernel()


def hessian_to_frequencies_modes(hessian, masses_amu):
    """Convert a PySCF Hessian into frequencies in cm^-1 and Cartesian modes."""

    natoms = len(masses_amu)
    h_flat = hessian.transpose(0, 2, 1, 3).reshape(3 * natoms, 3 * natoms)
    h_si = h_flat * (HARTREE_TO_J / (BOHR_TO_ANG * 1e-10) ** 2)

    mass_vec = np.repeat(np.asarray(masses_amu, dtype=float), 3) * AMU_TO_KG
    inv_sqrt_mass = 1.0 / np.sqrt(mass_vec)
    h_mass_weighted = h_si * np.outer(inv_sqrt_mass, inv_sqrt_mass)

    eigenvalues, eigenvectors = np.linalg.eigh(h_mass_weighted)
    frequencies = np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues)) / (2.0 * np.pi * C_LIGHT_CM_S)
    modes = eigenvectors * inv_sqrt_mass[:, np.newaxis]

    for index in range(modes.shape[1]):
        mode = modes[:, index]
        max_abs = np.max(np.abs(mode))
        if max_abs > 0:
            modes[:, index] = mode / max_abs

    return frequencies, modes


def real_mode_indices(natoms: int, linear: bool = False):
    """Return the normal mode indices after translations and rotations."""

    skipped = 5 if linear else 6
    return range(skipped, 3 * natoms)
