"""Example CPU/GPU benchmark invocation.

Run this after installing PySCF, ASE, and optionally GPU4PySCF:

    python examples/compare_cpu_gpu.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pyscf_molecule_vibration.benchmark import main


if __name__ == "__main__":
    main(["water", "--output-dir", "results"])
