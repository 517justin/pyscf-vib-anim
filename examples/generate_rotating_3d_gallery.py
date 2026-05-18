"""Generate rotating 3D vibration GIFs for all built-in molecules."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pyscf_molecule_vibration.library import get_demo_molecules
from pyscf_molecule_vibration.render import render_vibration_3d_gif


def stand_up_planar_ring(points):
    """Rotate an xy-plane aromatic molecule into an xz vertical plane."""

    rotated = points.copy()
    rotated[:, 1] = points[:, 2]
    rotated[:, 2] = points[:, 1]
    return rotated


def main():
    output_dir = Path(__file__).resolve().parents[1] / "assets" / "animations" / "rotating_3d"
    for molecule in get_demo_molecules().values():
        output = output_dir / f"{molecule.name}_rotating_3d.gif"
        positions = molecule.positions
        mode = molecule.mode
        if molecule.name in {"benzene", "naphthalene"}:
            positions = stand_up_planar_ring(positions)
            mode = stand_up_planar_ring(mode)

        render_vibration_3d_gif(
            molecule.symbols,
            positions,
            mode,
            output,
            frequency_cm1=molecule.frequency_cm1,
            title=f"{molecule.name.title()} rotating 3D",
            amplitude=0.50,
            frames=120,
            interval=70,
            rotation_degrees=360.0,
        )
        print(f"saved {output}")


if __name__ == "__main__":
    main()
