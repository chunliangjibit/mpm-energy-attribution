# Work-split diagnostic runs (2026-12-15)

`source_work_split_diagnostic.py` is `run_taylor_impact_benchmark.py` with observer-only
accumulators added (no change to the dynamics; `net_residual_frac` of `h02_proj` equals the
archived `runs_v5_variational/h0.20_apic_projection_cfl0.10` value, +2.14 %).

`diag_frac` (all normalized by K0, summed over steps):
- `A`     = W_g - sum f.y+   (midpoint vs post-projection grid velocity)
- `B`     = sum f.y+ + dU + dWp
- `Arows` = part of `A` on the wall rows z = -h and z = 0
- `Alow`  = part of `A` on nodes with mass < 0.05 x mean particle mass
- `R`     = R_WU = A + B

Runs: `h04_c{0.1,0.05,0.025}` copper (C = 0.013), `c0_h04_c*` copper with C = 0, `h02_proj`
projection wall at the baseline grid. `DIAG_INDEX.json` collects the numbers.
