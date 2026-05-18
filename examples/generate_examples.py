"""Generate README GIFs for the built-in example molecules."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pyscf_molecule_vibration.cli import render_demo
from pyscf_molecule_vibration.library import get_demo_molecules


def main():
    output_dir = Path(__file__).resolve().parents[1] / "assets" / "animations"
    for name in get_demo_molecules():
        records = render_demo(name, output_dir, amplitude=0.42, frames=36)
        print(f"saved {records[0]['gif']}")


if __name__ == "__main__":
    main()
