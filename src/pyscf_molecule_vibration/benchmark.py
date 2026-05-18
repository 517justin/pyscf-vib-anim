"""CPU/GPU comparison runner for PySCF and GPU4PySCF vibration jobs."""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import time
from pathlib import Path

from .analysis import compute_hessian, hessian_to_frequencies_modes, optimize_atoms, real_mode_indices
from .calculator import CalculationSettings
from .library import get_demo_molecules, make_ase_atoms


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def run_one(molecule_name: str, backend: str, settings: CalculationSettings, skip_opt: bool, fmax: float):
    if backend == "cpu" and not _has_module("pyscf"):
        return {"backend": backend, "status": "skipped", "reason": "pyscf is not installed"}
    if backend == "gpu" and not _has_module("gpu4pyscf"):
        return {"backend": backend, "status": "skipped", "reason": "gpu4pyscf is not installed"}
    if not _has_module("ase"):
        return {"backend": backend, "status": "skipped", "reason": "ase is not installed"}

    atoms = make_ase_atoms(molecule_name)

    t0 = time.perf_counter()
    if not skip_opt:
        atoms = optimize_atoms(atoms, settings, backend=backend, fmax=fmax, logfile=None)
    t1 = time.perf_counter()

    hessian = compute_hessian(atoms, settings, backend=backend)
    t2 = time.perf_counter()

    frequencies, _ = hessian_to_frequencies_modes(hessian, atoms.get_masses())
    linear = molecule_name == "co2"
    first_modes = list(real_mode_indices(len(atoms), linear=linear))[:3]

    return {
        "backend": backend,
        "status": "ok",
        "optimization_seconds": t1 - t0,
        "hessian_seconds": t2 - t1,
        "total_seconds": t2 - t0,
        "frequencies_cm1": {str(i): float(frequencies[i]) for i in first_modes},
    }


def markdown_table(molecule_name: str, records: list[dict]) -> str:
    rows = [
        "| Backend | Status | Optimization (s) | Hessian (s) | Total (s) | First real modes (cm^-1) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for record in records:
        if record["status"] != "ok":
            rows.append(f"| {record['backend']} | {record['status']}: {record['reason']} | - | - | - | - |")
            continue
        modes = ", ".join(f"{mode}: {freq:.1f}" for mode, freq in record["frequencies_cm1"].items())
        rows.append(
            f"| {record['backend']} | ok | {record['optimization_seconds']:.2f} | "
            f"{record['hessian_seconds']:.2f} | {record['total_seconds']:.2f} | {modes} |"
        )
    return f"## {molecule_name.title()} CPU/GPU benchmark\n\n" + "\n".join(rows) + "\n"


def build_parser():
    parser = argparse.ArgumentParser(description="Compare PySCF CPU and GPU4PySCF vibration timings.")
    parser.add_argument("molecule", choices=sorted(get_demo_molecules()), default="water", nargs="?")
    parser.add_argument("--output-dir", default="results", help="Directory for JSON and Markdown benchmark output.")
    parser.add_argument("--basis", default="6-31g*", help="Basis set.")
    parser.add_argument("--xc", default="b3lyp", help="DFT functional.")
    parser.add_argument("--skip-opt", action="store_true", help="Benchmark Hessian at the starting geometry.")
    parser.add_argument("--fmax", type=float, default=0.01, help="ASE optimization force convergence in eV/Angstrom.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = CalculationSettings(basis=args.basis, xc=args.xc)

    records = [run_one(args.molecule, backend, settings, args.skip_opt, args.fmax) for backend in ("cpu", "gpu")]
    payload = {
        "molecule": args.molecule,
        "basis": args.basis,
        "xc": args.xc,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "records": records,
    }

    json_path = output_dir / f"{args.molecule}_cpu_gpu_benchmark.json"
    md_path = output_dir / f"{args.molecule}_cpu_gpu_benchmark.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(markdown_table(args.molecule, records), encoding="utf-8")
    print(f"saved {json_path}")
    print(f"saved {md_path}")


if __name__ == "__main__":
    main()
