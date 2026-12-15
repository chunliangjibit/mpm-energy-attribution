# Taylor-impact benchmark (Figures 13–14)

Standalone axisymmetric MPM used for the engineering-impact section of the manuscript.
This directory is self-contained.

## Benchmark

Classical Taylor test on OFHC copper (Johnson & Holmquist 1988): cylinder
`L0 = 25.4 mm`, `D0 = 7.6 mm`, struck at `V0 = 190 m/s`, integrated to
`t = 80 µs`. Measured features `L = 16.2 mm`, `D = 13.5 mm`, and the bulge
`W = 10.1 mm` measured at `0.2 L0 = 5.08 mm` above the impact face
(Sulsky & Schreyer 1996; Ma et al. 2013). The error metric is
`mean error = ⅓(|ΔL|/L + |ΔD|/D + |ΔW|/W)` with the measured values in the
denominators.

Constitutive law: Johnson–Cook elastoplasticity,
`σy = (A + B ε̄p^n)(1 + C ln(ėp/ė0))`, with the copper constants used for this
benchmark by Sulsky & Schreyer and by Zhou et al.:
`ρ = 8940 kg/m³`, `E = 115 GPa`, `ν = 0.31`, `A = 65 MPa`, `B = 356 MPa`,
`n = 0.37`, `C = 0.013`, `ė0 = 1 /s`.
A 30CrMnSiNi2A steel bar (`A = 1269 MPa`, `B = 810.18 MPa`, `n = 0.479`,
`C = 0`), same geometry and speed, is a rate-independent contrast with no
experimental target.

## Files

| File | Role |
|---|---|
| `run_taylor_impact_benchmark.py` | Solver implementation (NumPy, standalone) |
| `make_fig13.py` | Reads `runs_v5_variational/` and generates Fig. 13 & 14 |
| `test_return_mapping.py` | Unit test for radial-return plasticity |
| `test_jaumann_rotation.py` | Unit test for Jaumann stress update |
| `runs_v5_variational/` | Archived runs quoted in the manuscript |
| `runs_supp_rate/` | Copper with the rate term removed (`--material copper_rate_free`), h = 0.2 mm, CFL 0.1 and 0.05 |
| `runs_supp_diag/` | Work-split diagnostic runs (projection wall, time-step sweeps); see its README |
| `logs_v5/` | Execution logs of the archived runs |

## Reproduction

Regenerate the figures from the archived runs:

```bash
python3 make_fig13.py
```

Run the unit tests:

```bash
python3 test_return_mapping.py
python3 test_jaumann_rotation.py
```

Execute a new Taylor-bar simulation:

```bash
python3 run_taylor_impact_benchmark.py --dx 0.4e-3 --run-id my_run
```

This creates `my_run/` with configuration, history CSV, final geometry PNG, and summary JSON.

## Implementation notes

- Requires only NumPy
- Axisymmetric APIC transfer with variational symmetry-axis boundary
- Jaumann corotational stress rate
- Johnson-Cook plasticity with backward-Euler radial return
- Explicit momentum update with penalty contact (rigid wall at z=0)
