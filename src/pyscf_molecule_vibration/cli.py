"""Command line entry point for vibration animations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .analysis import compute_hessian, hessian_to_frequencies_modes, optimize_atoms, real_mode_indices
from .calculator import CalculationSettings
from .library import get_demo_molecules, make_ase_atoms
from .render import render_vibration_gif


def build_parser():
    parser = argparse.ArgumentParser(description="Generate molecular vibration GIF animations with PySCF.")
    parser.add_argument("molecule", choices=sorted(get_demo_molecules()), help="Built-in molecule name.")
    parser.add_argument("--output-dir", default="assets/animations", help="Directory for generated GIFs.")
    parser.add_argument("--basis", default="6-31g*", help="PySCF basis set.")
    parser.add_argument("--xc", default="b3lyp", help="DFT exchange-correlation functional.")
    parser.add_argument("--backend", choices=["cpu", "gpu"], default="cpu", help="PySCF backend.")
    parser.add_argument("--mode", type=int, default=None, help="Normal mode index to render. Defaults to the first real mode.")
    parser.add_argument("--all-modes", action="store_true", help="Render all real modes.")
    parser.add_argument("--demo", action="store_true", help="Use built-in qualitative demo vectors instead of PySCF.")
    parser.add_argument("--skip-opt", action="store_true", help="Skip ASE BFGS optimization before the Hessian.")
    parser.add_argument("--amplitude", type=float, default=0.35, help="Animation displacement scale in Angstrom.")
    parser.add_argument("--frames", type=int, default=36, help="Number of GIF frames.")
    return parser


def render_demo(molecule_name: str, output_dir: Path, amplitude: float, frames: int):
    molecule = get_demo_molecules()[molecule_name]
    output = output_dir / f"{molecule.name}_demo.gif"
    render_vibration_gif(
        molecule.symbols,
        molecule.positions,
        molecule.mode,
        output,
        frequency_cm1=molecule.frequency_cm1,
        title=f"{molecule.name.title()} demo: {molecule.description}",
        amplitude=amplitude,
        frames=frames,
    )
    return [{"molecule": molecule.name, "mode": "demo", "frequency_cm1": molecule.frequency_cm1, "gif": str(output)}]


def render_pyscf(args, output_dir: Path):
    settings = CalculationSettings(basis=args.basis, xc=args.xc)
    atoms = make_ase_atoms(args.molecule)
    if not args.skip_opt:
        atoms = optimize_atoms(atoms, settings, backend=args.backend, logfile=str(output_dir / f"{args.molecule}_opt.log"))

    hessian = compute_hessian(atoms, settings, backend=args.backend)
    frequencies, modes = hessian_to_frequencies_modes(hessian, atoms.get_masses())
    linear = args.molecule == "co2"
    mode_indices = list(real_mode_indices(len(atoms), linear=linear))
    if args.mode is not None:
        mode_indices = [args.mode]
    elif not args.all_modes:
        mode_indices = [mode_indices[0]]

    records = []
    symbols = atoms.get_chemical_symbols()
    positions = atoms.get_positions()
    for mode_index in mode_indices:
        output = output_dir / f"{args.molecule}_{args.backend}_mode_{mode_index}.gif"
        render_vibration_gif(
            symbols,
            positions,
            modes[:, mode_index].reshape(len(atoms), 3),
            output,
            frequency_cm1=float(frequencies[mode_index]),
            title=f"{args.molecule.title()} mode {mode_index}",
            amplitude=args.amplitude,
            frames=args.frames,
        )
        records.append(
            {
                "molecule": args.molecule,
                "backend": args.backend,
                "mode": mode_index,
                "frequency_cm1": float(frequencies[mode_index]),
                "gif": str(output),
            }
        )
    return records


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.demo:
        records = render_demo(args.molecule, output_dir, args.amplitude, args.frames)
    else:
        records = render_pyscf(args, output_dir)

    summary = output_dir / f"{args.molecule}_summary.json"
    summary.write_text(json.dumps(records, indent=2), encoding="utf-8")
    for record in records:
        print(f"saved {record['gif']}")


if __name__ == "__main__":
    main()
