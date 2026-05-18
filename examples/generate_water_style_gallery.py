"""Generate a water GIF gallery with several rendering styles."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pyscf_molecule_vibration.library import get_demo_molecules
from pyscf_molecule_vibration.render import (
    render_vibration_3d_gif,
    render_vibration_arrows_gif,
    render_vibration_ghost_gif,
    render_vibration_gif,
)


def main():
    output_dir = Path(__file__).resolve().parents[1] / "assets" / "animations" / "water_styles"
    water = get_demo_molecules()["water"]

    jobs = [
        (
            "water_projection_xz.gif",
            render_vibration_gif,
            {"view": "xz", "title": "Water projection: xz"},
        ),
        (
            "water_projection_xy.gif",
            render_vibration_gif,
            {"view": "xy", "title": "Water projection: xy"},
        ),
        (
            "water_arrows.gif",
            render_vibration_arrows_gif,
            {"view": "xz", "title": "Water displacement arrows"},
        ),
        (
            "water_ghost_overlay.gif",
            render_vibration_ghost_gif,
            {"view": "xz", "title": "Water ghost overlay"},
        ),
        (
            "water_rotating_3d.gif",
            render_vibration_3d_gif,
            {"title": "Water rotating 3D", "rotation_degrees": 360.0},
        ),
    ]

    for filename, renderer, kwargs in jobs:
        output = output_dir / filename
        renderer(
            water.symbols,
            water.positions,
            water.mode,
            output,
            frequency_cm1=water.frequency_cm1,
            amplitude=0.50 if "3d" in filename else 0.42,
            frames=120 if "3d" in filename else 36,
            interval=70 if "3d" in filename else 55,
            **kwargs,
        )
        print(f"saved {output}")


if __name__ == "__main__":
    main()
