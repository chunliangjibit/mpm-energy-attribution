# Environment recorded with the runs

| Item | Value |
|---|---|
| OS | Linux 6.6.84 x86-64, glibc 2.38 |
| Python | 3.10.20 (conda-forge) |
| NumPy | 2.2.6 |
| SciPy | 1.15.2 |
| Matplotlib | 3.10.8 |
| Threads | OMP/OPENBLAS/MKL/NUMEXPR/BLIS = 1 |

The per-run copies are authoritative: `experiments/*/…/environment.json` and
`reproduction/core_cases/environment.json`.

## Requirements for the scripts in this repository

The figure generator and the Taylor-bar implementation need only NumPy, SciPy
and Matplotlib. Taichi appears in the recorded environments because the
production solver, which is not distributed here, used it.

## Figure regeneration

`build_evidence_figures.py` imports NumPy, SciPy and Matplotlib only. It never
imports or starts a solver.
