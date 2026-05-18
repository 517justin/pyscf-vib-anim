"""Run a real PySCF/ASE water vibration calculation and save all modes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pyscf_molecule_vibration.cli import main


if __name__ == "__main__":
    main(["water", "--all-modes", "--output-dir", "assets/animations"])
