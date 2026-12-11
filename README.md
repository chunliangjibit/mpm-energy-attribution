# Energy attribution for axisymmetric particle–grid dynamics

Archived results and analysis code for the manuscript

> **Decoupling energy balance, transfer consistency, and response accuracy in
> axisymmetric particle–grid dynamics**

This repository holds the data behind every figure and table of the paper, the
generator that rebuilds those figures, the independent transfer audit, and a
standalone NumPy implementation of the Taylor-bar impact. The production
particle–grid solver is not distributed here.

## Layout

```
papers/paper1_numerical_method/
  build_evidence_figures.py         figure generator (reads archived results)
  run_transfer_audit.py             independent transfer audit
  21_cpm_scope_and_independent_audit.md  audit protocol
  *.csv, *.json                     per-figure data tables
  experiments/
    elastic_transfer/               periodic elastic MPM wave, five settings
    ordinary_elastic_archive/       cylindrical and smooth-wave refinements
    transfer_audit/                 transport and scatter audits (created by run_transfer_audit.py)
    transfer_dissipation/           unforced transfer decomposition
    taylor_impact/                  copper and steel Taylor bars (NumPy solver,
                                    make_fig13.py)
  reproduction/core_cases/          two-body and release cases: configuration,
                                    summary and history files
```

Case directories record configuration, execution environment, and results:

* `experiments/elastic_transfer/r1/`: `config.json`, `command.txt`, `environment.json`
* `experiments/ordinary_elastic_archive/r1/*/`: `command.txt`, `config_snapshot.json` (no per-case environment file)
* `reproduction/core_cases/*/`: `config.json` or `config.launch.json`; environment recorded in the shared `core_cases/environment.json`

All cases keep `summary.json` and `history.csv`. Where a figure reads them, saved fields are also present. Every quoted number traces to one of these files.

## Rebuild the figures

```bash
python3 -m pip install numpy scipy matplotlib
python3 papers/paper1_numerical_method/build_evidence_figures.py --elastic-evidence
```

A successful run prints

```
{"elastic_steps": 2816, "cylinder_cases": 5, "status": "passed"}
```

and rewrites the data tables under `papers/paper1_numerical_method/` from the
archived results. The Taylor-bar figures are rebuilt by

```bash
python3 papers/paper1_numerical_method/experiments/taylor_impact/make_fig13.py
```

which is self-contained NumPy and shares no code with the production solver.

The independent transfer audit can be re-executed with

```bash
python3 papers/paper1_numerical_method/run_transfer_audit.py --run-id <run_id>
```

## What is not included

* The production particle–grid solver source and its per-case copies.
* Superseded parameter runs and intermediate diagnostic sweeps.
* Snapshots larger than a few tens of megabytes that no figure reads.

The archived configuration and summary files remain sufficient to rebuild every
figure and table in the paper. Re-executing a case from its saved settings
requires the production solver, which is available from the corresponding
author under the terms stated in the article.

## Provenance note

Records released here omit internal module names from their provenance maps, and
the digests stored alongside each summary refer to the released copies. The
physical results — configurations, energies, histories and derived tables — are
unchanged from the recorded runs.

## License

Code: MIT ([LICENSE](LICENSE)). Archived data and figures: CC BY 4.0
([LICENSE-DATA](LICENSE-DATA)).

## Citation

See [CITATION.cff](CITATION.cff). Until the article appears, please cite the
manuscript as submitted.
