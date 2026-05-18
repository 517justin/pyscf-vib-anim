"""ASE calculator wrapper for PySCF DFT energies and forces."""

from __future__ import annotations

from dataclasses import dataclass

from .constants import HARTREE_BOHR_TO_EV_ANG, HARTREE_TO_EV


@dataclass(frozen=True)
class CalculationSettings:
    basis: str = "6-31g*"
    xc: str = "b3lyp"
    charge: int = 0
    spin: int = 0
    verbose: int = 0


def atoms_to_pyscf_mol(atoms, settings: CalculationSettings):
    """Convert an ASE Atoms object into a PySCF Mole."""

    try:
        from pyscf import gto
    except ImportError as exc:
        raise ImportError("PySCF is required for quantum chemistry calculations.") from exc

    atom_lines = [
        f"{symbol} {xyz[0]:.10f} {xyz[1]:.10f} {xyz[2]:.10f}"
        for symbol, xyz in zip(atoms.get_chemical_symbols(), atoms.get_positions())
    ]

    mol = gto.Mole()
    mol.atom = "\n".join(atom_lines)
    mol.basis = settings.basis
    mol.charge = settings.charge
    mol.spin = settings.spin
    mol.unit = "Angstrom"
    mol.verbose = settings.verbose
    mol.build()
    return mol


def make_rks(mol, settings: CalculationSettings, backend: str = "cpu"):
    """Build a CPU PySCF or GPU4PySCF RKS object."""

    if backend == "gpu":
        try:
            import gpu4pyscf.dft as dft
        except ImportError as exc:
            raise ImportError("gpu4pyscf is required for backend='gpu'.") from exc
    elif backend == "cpu":
        from pyscf import dft
    else:
        raise ValueError("backend must be 'cpu' or 'gpu'")

    mf = dft.RKS(mol)
    mf.xc = settings.xc
    return mf


def make_ase_calculator(settings: CalculationSettings, backend: str = "cpu"):
    """Create an ASE-compatible calculator backed by PySCF."""

    try:
        from ase.calculators.calculator import Calculator, all_changes
    except ImportError as exc:
        raise ImportError("ASE is required for geometry optimization.") from exc

    class PySCFCalculator(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            mol = atoms_to_pyscf_mol(atoms, settings)
            mf = make_rks(mol, settings, backend=backend)
            energy_hartree = mf.kernel()
            self.results["energy"] = energy_hartree * HARTREE_TO_EV

            if "forces" in properties:
                gradient = mf.nuc_grad_method().kernel()
                self.results["forces"] = -gradient * HARTREE_BOHR_TO_EV_ANG

    return PySCFCalculator()
