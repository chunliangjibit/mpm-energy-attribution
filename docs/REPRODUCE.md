# Reproducing the figures and tables

Figure rebuilding runs from archived results. The Taylor-bar benchmark and the
one-dimensional transfer audit are self-contained scripts that can be rerun.

## 1. Rebuild elastic verification figures

```bash
python3 -m pip install "numpy>=2.2" "scipy>=1.15" "matplotlib>=3.10"
python3 papers/paper1_numerical_method/build_evidence_figures.py --elastic-evidence
```

Expected output:

```
{"elastic_steps": 2816, "cylinder_cases": 5, "status": "passed"}
```

The generator reads the archived histories and saved fields, checks each against
its recorded identity, and rewrites the CSV tables that the figures consume.

**Scope:** This mode regenerates the elastic MPM energy response figure and the
cylindrical geometry comparison figure from the archived results. Other figures'
CSV data tables are provided pre-generated in the repository.

## 2. Taylor-bar impact (Figure 13 and Figure 14)

```bash
python3 papers/paper1_numerical_method/experiments/taylor_impact/make_fig13.py
```

The script reads `runs_v5_variational/`.

## 3. Independent transfer audit

```bash
python3 papers/paper1_numerical_method/run_transfer_audit.py --run-id <run_id>
```

Example:

```bash
python3 papers/paper1_numerical_method/run_transfer_audit.py --run-id my_audit_r1
```

This creates `papers/paper1_numerical_method/experiments/transfer_audit/<run_id>/`
containing configuration, histories, and summary. The audit is self-contained and verifies 1D periodic transfer under force-free conditions.

## 4. Case records

Case directories record their settings in `config.json`, `config.launch.json`, or `command.txt`.
Environment details are in `environment.json` (either per-case or shared at the experiment level).
