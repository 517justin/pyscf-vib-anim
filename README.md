# PySCF Vibration Animation

**Suggested repo name:** `pyscf-vib-anim`

This mini-project turns PySCF frequency calculations into rotating molecule vibration animations that can be shown directly in a GitHub README. The main implementation focus is the ASE bridge: PySCF does not ship an official ASE calculator, so this repo includes a compact calculator that gives ASE BFGS optimizers PySCF DFT energies and analytic nuclear gradients.

The resulting workflow is:

1. Build an ASE `Atoms` object for a molecule.
2. Optimize the geometry with ASE while evaluating energies and forces in PySCF.
3. Compute an analytic PySCF RKS Hessian.
4. Convert the Hessian into mass-weighted normal modes and frequencies.
5. Render each vibration as a rotating 3D GIF with Matplotlib and Pillow.

## Example Animations

The GIFs below are generated from built-in qualitative demo displacement vectors so the README works without a quantum chemistry install. For real frequencies and real normal modes, run the PySCF commands in the next section.

| Molecule | Rotating 3D animation |
|---|---|
| Water, O-H stretch | ![Water rotating 3D](assets/animations/rotating_3d/water_rotating_3d.gif) |
| Carbon dioxide, asymmetric stretch | ![CO2 rotating 3D](assets/animations/rotating_3d/co2_rotating_3d.gif) |
| Ammonia, umbrella bend | ![Ammonia rotating 3D](assets/animations/rotating_3d/ammonia_rotating_3d.gif) |
| Methane, symmetric stretch | ![Methane rotating 3D](assets/animations/rotating_3d/methane_rotating_3d.gif) |
| Benzene, ring breathing | ![Benzene rotating 3D](assets/animations/rotating_3d/benzene_rotating_3d.gif) |
| Naphthalene, fused-ring breathing | ![Naphthalene rotating 3D](assets/animations/rotating_3d/naphthalene_rotating_3d.gif) |

## Rotating 3D Gallery

These animations use the same slow full-turn 3D camera style, which helps show both the vibration and molecular geometry. Benzene and naphthalene are rendered with their aromatic rings standing upright so the ring structure is easier to inspect.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

For NVIDIA GPU acceleration:

```bash
pip install -e ".[gpu]"
```

## Generate Demo GIFs

```bash
python examples/generate_examples.py
```

These demo GIFs are useful for documentation and CI because they only need NumPy, Matplotlib, and Pillow.

## Run a Real PySCF Vibration Calculation

```bash
pyscf-vibrate water --all-modes --output-dir assets/animations
```

Useful variants:

```bash
pyscf-vibrate co2 --all-modes --skip-opt
pyscf-vibrate ammonia --mode 6 --basis 6-31g* --xc b3lyp
pyscf-vibrate methane --backend gpu --mode 9
```

The CPU path uses:

```python
from pyscf import gto, dft
from pyscf.hessian import rks as rks_hessian
```

The GPU path swaps the DFT and Hessian modules:

```python
from pyscf import gto
import gpu4pyscf.dft as dft
from gpu4pyscf.hessian import rks as rks_hessian
```

## ASE Implementation Notes

The most important part of this implementation is `PySCFCalculator` in `src/pyscf_molecule_vibration/calculator.py`.

ASE expects energies in eV and forces in eV/Angstrom. PySCF returns SCF energies in Hartree and nuclear gradients in Hartree/Bohr, so the calculator converts:

```text
energy: Hartree -> eV
force: -gradient Hartree/Bohr -> eV/Angstrom
```

That makes the rest of the workflow feel like normal ASE:

```python
atoms.calc = make_ase_calculator(settings)
optimizer = BFGS(atoms)
optimizer.run(fmax=0.01)
```

After optimization, the code avoids finite-difference force calculations and asks PySCF for an analytic Hessian. This is faster and cleaner than numerical Hessians for small and medium molecules.

## CPU vs GPU Benchmark

Run one molecule:

```bash
pyscf-vibrate-benchmark water --output-dir results
```

Run the larger benchmark molecules:

```bash
pyscf-vibrate-benchmark benzene --output-dir results --skip-opt
pyscf-vibrate-benchmark naphthalene --output-dir results --skip-opt
```

The benchmark writes JSON and Markdown files such as:

- `results/water_cpu_gpu_benchmark.json`
- `results/water_cpu_gpu_benchmark.md`
- `results/benzene_cpu_gpu_benchmark.md`
- `results/naphthalene_cpu_gpu_benchmark.md`

Results from `pyscf-env` with `pyscf 2.12.1`, `gpu4pyscf 1.6.1`, and `ase 3.28.0`:

| Molecule | Atoms | Benchmark | CPU PySCF Hessian (s) | GPU4PySCF Hessian (s) | Speedup | First real modes (cm^-1) |
|---|---:|---|---:|---:|---:|---|
| Water | 3 | ASE opt + Hessian | 0.57 | 6.48 | 0.09x | 1711.3, 3721.7, 3845.0 |
| Benzene | 12 | Hessian only | 63.21 | 21.29 | 2.97x | 412.6, 412.9, 619.4 |
| Naphthalene | 18 | Hessian only | 224.21 | 55.37 | 4.05x | 151.2, 199.2, 368.5 |

Water is too small to benefit from GPU acceleration; initialization and transfer overhead dominate. Benzene and naphthalene show the intended scaling behavior: matching frequencies with a clear GPU Hessian speedup as the molecule grows.

The full water timing including optimization was:

| Backend | Optimization (s) | Hessian (s) | Total (s) |
|---|---:|---:|---:|
| CPU PySCF | 0.90 | 0.57 | 1.47 |
| GPU4PySCF | 11.35 | 6.48 | 17.84 |

## Project Layout

```text
pyscf-vib-anim/
  README.md
  pyproject.toml
  requirements.txt
  assets/animations/
  examples/
    generate_examples.py
    run_pyscf_water.py
    compare_cpu_gpu.py
  src/pyscf_molecule_vibration/
    calculator.py
    analysis.py
    render.py
    cli.py
    benchmark.py
```

## Common Molecules Included

- `water`
- `co2`
- `ammonia`
- `methane`
- `benzene`
- `naphthalene`

Each molecule has a built-in starting geometry and a demo vector. The same names are accepted by the real PySCF CLI.
