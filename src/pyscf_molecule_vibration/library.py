"""Small molecule examples and demo-mode vibration vectors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DemoMolecule:
    name: str
    symbols: tuple[str, ...]
    positions: np.ndarray
    mode: np.ndarray
    frequency_cm1: float
    description: str


def get_demo_molecules() -> dict[str, DemoMolecule]:
    """Return built-in molecules for quick animation demos.

    These vectors are qualitative, hand-normalized displacements. Use the
    PySCF workflow for publication-quality frequencies and normal modes.
    """

    water_pos = np.array(
        [
            [0.0000, 0.7570, 0.5860],
            [0.0000, -0.7570, 0.5860],
            [0.0000, 0.0000, 0.0000],
        ],
        dtype=float,
    )
    water_mode = np.array(
        [
            [0.0, 0.34, 0.16],
            [0.0, -0.34, 0.16],
            [0.0, 0.0, -0.10],
        ],
        dtype=float,
    )

    co2_pos = np.array(
        [
            [0.0000, 0.0000, -1.1600],
            [0.0000, 0.0000, 0.0000],
            [0.0000, 0.0000, 1.1600],
        ],
        dtype=float,
    )
    co2_mode = np.array(
        [
            [0.0, 0.0, -0.32],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.32],
        ],
        dtype=float,
    )

    ammonia_pos = np.array(
        [
            [0.0000, 0.0000, 0.1500],
            [0.0000, 0.9400, -0.2500],
            [0.8140, -0.4700, -0.2500],
            [-0.8140, -0.4700, -0.2500],
        ],
        dtype=float,
    )
    ammonia_mode = np.array(
        [
            [0.0, 0.0, 0.32],
            [0.0, 0.0, -0.20],
            [0.0, 0.0, -0.20],
            [0.0, 0.0, -0.20],
        ],
        dtype=float,
    )

    methane_pos = np.array(
        [
            [0.0000, 0.0000, 0.0000],
            [0.6290, 0.6290, 0.6290],
            [-0.6290, -0.6290, 0.6290],
            [-0.6290, 0.6290, -0.6290],
            [0.6290, -0.6290, -0.6290],
        ],
        dtype=float,
    )
    methane_mode = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.22, 0.22, 0.22],
            [-0.22, -0.22, 0.22],
            [-0.22, 0.22, -0.22],
            [0.22, -0.22, -0.22],
        ],
        dtype=float,
    )

    benzene_pos = np.array(
        [
            [1.3970, 0.0000, 0.0000],
            [0.6985, 1.2100, 0.0000],
            [-0.6985, 1.2100, 0.0000],
            [-1.3970, 0.0000, 0.0000],
            [-0.6985, -1.2100, 0.0000],
            [0.6985, -1.2100, 0.0000],
            [2.4810, 0.0000, 0.0000],
            [1.2405, 2.1487, 0.0000],
            [-1.2405, 2.1487, 0.0000],
            [-2.4810, 0.0000, 0.0000],
            [-1.2405, -2.1487, 0.0000],
            [1.2405, -2.1487, 0.0000],
        ],
        dtype=float,
    )
    benzene_mode = benzene_pos.copy()
    benzene_mode[:, 2] = 0.0
    benzene_mode = benzene_mode / np.max(np.linalg.norm(benzene_mode, axis=1))

    naphthalene_pos = np.array(
        [
            [2.40454935, -0.78356476, -0.11609989],
            [2.45558775, 0.60725244, -0.10316451],
            [1.27420212, 1.34828883, -0.04222181],
            [0.02592893, 0.70655971, 0.00658309],
            [-1.17198962, 1.43703000, 0.06813389],
            [-2.40454863, 0.78356450, 0.11611608],
            [-2.45558717, -0.60725262, 0.10317762],
            [-1.27420152, -1.34828911, 0.04223501],
            [-0.02592784, -0.70656000, -0.00655616],
            [1.17198976, -1.43703015, -0.06812703],
            [3.32366753, -1.36156921, -0.16354929],
            [3.41462703, 1.11712393, -0.14049544],
            [1.33426623, 2.43415640, -0.03304016],
            [-1.15230513, 2.52436246, 0.07912944],
            [-3.32366705, 1.36156942, 0.16355400],
            [-3.41462806, -1.11712325, 0.14047679],
            [-1.33426643, -2.43415636, 0.03301799],
            [1.15230276, -2.52436225, -0.07916961],
        ],
        dtype=float,
    )
    naphthalene_mode = naphthalene_pos.copy()
    naphthalene_mode[:, 2] = 0.0
    naphthalene_mode = naphthalene_mode / np.max(np.linalg.norm(naphthalene_mode, axis=1))

    return {
        "water": DemoMolecule("water", ("H", "H", "O"), water_pos, water_mode, 3657.0, "O-H symmetric stretch"),
        "co2": DemoMolecule("co2", ("O", "C", "O"), co2_pos, co2_mode, 2349.0, "O=C=O asymmetric stretch"),
        "ammonia": DemoMolecule("ammonia", ("N", "H", "H", "H"), ammonia_pos, ammonia_mode, 950.0, "umbrella bend"),
        "methane": DemoMolecule("methane", ("C", "H", "H", "H", "H"), methane_pos, methane_mode, 2917.0, "C-H symmetric stretch"),
        "benzene": DemoMolecule(
            "benzene",
            ("C", "C", "C", "C", "C", "C", "H", "H", "H", "H", "H", "H"),
            benzene_pos,
            benzene_mode,
            992.0,
            "ring breathing",
        ),
        "naphthalene": DemoMolecule(
            "naphthalene",
            ("C", "C", "C", "C", "C", "C", "C", "C", "C", "C", "H", "H", "H", "H", "H", "H", "H", "H"),
            naphthalene_pos,
            naphthalene_mode,
            780.0,
            "fused-ring breathing",
        ),
    }


def make_ase_atoms(name: str):
    """Build ASE Atoms for a named built-in molecule."""

    try:
        from ase import Atoms
    except ImportError as exc:
        raise ImportError("ASE is required to create Atoms objects.") from exc

    molecule = get_demo_molecules()[name]
    return Atoms(symbols=list(molecule.symbols), positions=molecule.positions.copy())
