# continuum-shapeforce-pck

Open-source implementation for the accepted IEEE/ASME Transactions on
Mechatronics / AIM 2026 Focused Section paper:

> Integrated Shape-Force Estimation for Continuum Robots: A Virtual-Work and
> Polynomial-Curvature Framework

Repository URL:
https://github.com/Guoqingzhangwade/continuum-shapeforce-pck

This repository provides a compact Python implementation of the core method:

- polynomial-curvature shape representation,
- virtual-work-based estimation of force components compatible with the assumed deformation/loading subspace,
- integrated shape-force estimation for continuum robots,
- simulation and demo examples for basic use and inspection.

The modal shape state follows the manuscript notation
`S = [m0, m1, m2, delta]^T`, where
`kappa(s) = m0 + m1*s + m2*s^2` and `delta` is the bending-plane angle.

This public release focuses on the core implementation and simulation/demo
examples.

## Repository Contents

```text
continuum-shapeforce-pck/
|-- scripts/
|   |-- reproduce_sim_estimation_results_overview.py
|   |-- benchmark_semianalytic_jacobian.py
|   |-- demo_planar_shape_force.py
|   |-- demo_spatial_shape.py
|   |-- demo_wrench_estimation.py
|   |-- pck_shape_estimation_6D_joint.py
|   `-- plot_shape_force_correlation.py
|-- requirements.txt
|-- CITATION.cff
|-- LICENSE
`-- README.md
```

## Installation

Create and activate a virtual environment, then install the required packages.

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force outputs | Out-Null
```

Bash:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
mkdir -p outputs
```

The scripts have been used with Python 3.8+ and depend on NumPy, SciPy,
Matplotlib, and Pandas.

## Usage

Generate the public simulation overview figure associated with the manuscript:

```powershell
python scripts\reproduce_sim_estimation_results_overview.py `
    --tensions "[5,0,0,5]" `
    --Fx-levels "[-4.0,-2.0,0.0,2.0,4.0]" `
    --Fz-levels "[-2.0,0.0,2.0]" `
    --NTRIALS 5 --seed 42 `
    --collect-forces --force-panel `
    --save-fig sim_estimation_results_overview.pdf --show
```

The overview script uses the semi-analytic residual Jacobian and fast
quadrature tip model by default. The previous SciPy finite-difference fallback
is available with `--jacobian none` or `--jacobian finite-difference`.

The generated `sim_estimation_results_overview.pdf` is ignored by git by
default. Include it only if you intentionally want to publish a reference
figure in the repository.

Benchmark the semi-analytic Jacobian against the finite-difference fallback:

```powershell
python scripts\benchmark_semianalytic_jacobian.py --quick
```

The manuscript reports an approximately 200x speedup in the tested setting;
the measured timing depends on hardware, Python version, and installed package
versions.

Run a planar shape-estimation demo and save summary tables:

```powershell
python scripts\demo_planar_shape_force.py `
  --grid-mode compass3 `
  --Fgrid "[[1.0,1.0]]" `
  --tensions "[[2,2,0,0],[4,4,0,0]]" `
  --NTRIALS 5 `
  --seed 42 `
  --shape-table `
  --shape-table-path outputs\shape_table.csv `
  --shape-overall-mae `
  --shape-overall-mae-path outputs\shape_overall_mae.csv
```

Run the spatial shape visualization:

```powershell
python scripts\demo_spatial_shape.py `
  --tensions "[[2,0,0,2]]" `
  --Fgrid "[[1.0,1.0]]" `
  --NTRIALS 5 `
  --seed 42 `
  --suptitle `
  --save-fig outputs\spatial_shape_demo.png
```

Use `--help` on any script to inspect its available options.

## Quick Checks

Run these lightweight checks after installation to verify the public scripts
and generated-output paths:

```powershell
python -m compileall -q scripts
python scripts\reproduce_sim_estimation_results_overview.py --help
python scripts\benchmark_semianalytic_jacobian.py --quick
```

Generate compact shape-demo CSV files:

```powershell
python scripts\demo_planar_shape_force.py `
  --grid-mode compass3 `
  --Fgrid "[[1.0,1.0]]" `
  --tensions "[[2,2,0,0],[4,4,0,0]]" `
  --NTRIALS 3 `
  --seed 42 `
  --shape-table `
  --shape-table-path outputs\quick_shape_table.csv `
  --shape-overall-mae `
  --shape-overall-mae-path outputs\quick_shape_overall_mae.csv
```

Generate an inspectable spatial visualization:

```powershell
python scripts\demo_spatial_shape.py `
  --tensions "[[2,0,0,2]]" `
  --Fgrid "[[1.0,1.0]]" `
  --NTRIALS 3 `
  --seed 42 `
  --suptitle `
  --save-fig outputs\quick_spatial_shape.png
```

## Script Guide

| Script | Purpose |
| --- | --- |
| `reproduce_sim_estimation_results_overview.py` | Main simulation overview figure associated with the manuscript. |
| `benchmark_semianalytic_jacobian.py` | Timing comparison between finite-difference and semi-analytic Jacobian shape solvers. |
| `demo_planar_shape_force.py` | Planar PCK0/PCK1/PCK2 shape estimation and virtual-work force estimation demo. |
| `demo_spatial_shape.py` | 3D visualization of the estimated backbone and bending plane. |
| `demo_wrench_estimation.py` | Advanced diagnostic script for testing planar virtual-work force-estimation variants. |
| `pck_shape_estimation_6D_joint.py` | Main joint shape-force estimation script for the assumed deformation/loading subspace. |
| `plot_shape_force_correlation.py` | Helper plot for compatible shape/force summary tables generated by stable configurations. |

## Notes

This repository is intended as a compact public implementation release. It
provides the main polynomial-curvature estimators, the virtual-work
force-estimation examples, the public simulation overview script, and
lightweight demos for inspecting the workflow. Generated outputs should be
written under `outputs/`, which is ignored by git.

The main manuscript overview script is the recommended entry point for
inspecting the integrated shape-force estimation results.

The scripts are intended for the public simulation/demo workflows documented
above, not as a full reproduction package for every manuscript result.

## Citation

If you use this code, please cite the associated paper:

```bibtex
@article{zhang2026integrated,
  title   = {Integrated Shape-Force Estimation for Continuum Robots: A Virtual-Work and Polynomial-Curvature Framework},
  author  = {Zhang, Guoqing},
  journal = {IEEE/ASME Transactions on Mechatronics},
  year    = {2026},
  note    = {To appear}
}
```

Please update the citation with the final author list, DOI, volume, issue,
pages, and publication date once they are assigned by the publisher.

For the paper footnote:

```latex
The open-source implementation is available at:
\url{https://github.com/Guoqingzhangwade/continuum-shapeforce-pck}.
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
