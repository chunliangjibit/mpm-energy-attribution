"""Dense Courant-number scan of FLIP-alpha over one period (Table 2 of the manuscript).

The minimum of the one-period loss against Cr is located on a dense grid rather
than on the seven-point grid of period_scan.  Reuses td1d.step; does not modify
period_scan or td1d.

Grid: m = 1, frozen particles, staggered initial strain, amplitude 1e-3,
quadratic and cubic B-splines, alpha in {1, 0.99, 0.999}, n in {32, 64, 128}.
Cr is scanned logarithmically from Cr_min to Cr_max; N = n / Cr steps per period
(T = 1 for m = 1).

Two minima are reported for each setting, following THEORY.md 5.4:
  * final  -- minimum of the one-period physical energy change
  * modal  -- minimum of the accumulated modal factor 1 - |lambda|^{2N},
              taken from the Bloch matrix of the same linearized step.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import pathlib

import numpy as np

import bloch
import td1d

NS = (32, 64, 128)
ALPHAS = (1.0, 0.99, 0.999)
BASES = ("quad", "cubic")
CR_MIN, CR_MAX, N_CR = 0.05, 1.6, 60
AMP = 1e-3
PPC, OFFSET = 2, 0.381
BLOWUP = 10.0


def one_period(n, cr, alpha, basis):
    """Run one period at Courant number cr; return the transferable quantities."""
    m = 1
    steps = max(1, int(round(n / cr)))
    kappa = 2 * math.pi * m
    X = (np.arange(PPC * n) + OFFSET) / (PPC * n)
    mass = np.full(len(X), 1.0 / len(X))
    V0 = mass.copy()
    dt = 1.0 / (m * steps)
    _, v, C, _ = td1d.reference(X, 0.0, AMP, kappa)
    F = td1d.reference(X, 0.5 * dt, AMP, kappa)[3]
    C = np.zeros_like(C)                      # FLIP keeps C = 0
    state = (X.copy(), v, C, F)
    E0 = td1d.kinetic(v, mass) + 0.5 * float(np.dot(V0, (F - 1.0) ** 2))
    Ls = Lf = 0.0
    blown = False
    for s in range(steps):
        if td1d.kinetic(state[1], mass) > BLOWUP * E0:
            blown = True
            break
        state, row = td1d.step(state, mass, V0, n, dt, 1.0, "flip", alpha, basis, False)
        Ls += row["L_s"]
        Lf += row["L_f"]
    x, v, C, F = state
    K = td1d.kinetic(v, mass)
    U = 0.5 * float(np.dot(V0, (F - 1.0) ** 2))
    # loss_* are positive monotone measures; final_rel is the signed energy change.
    # For FLIP the summed L_s + L_f is NOT the permanent loss (the particle velocity
    # survives the scatter), so it is stored for reference and never minimised.
    return dict(n=n, cr=n / steps, steps=steps, alpha=alpha, basis=basis,
                final_rel=(K + U - E0) / E0,
                loss_final=-(K + U - E0) / E0,
                ls_plus_lf_rel=-(Ls + Lf) / E0,
                blown=blown)


def modal_loss(n, cr, alpha, basis):
    """Accumulated modal factor 1 - |lambda|^{2N} over one period.

    Uses bloch.acoustic_pair, which isolates the two acoustic eigenvalues of the
    same linearized step (null space and particle-velocity memory excluded).
    The slower of the pair sets the factor; the pair is conjugate at small Cr.
    """
    steps = max(1, int(round(n / cr)))
    kh = 2 * math.pi / n
    try:
        pair, _ = bloch.acoustic_pair(kh, cr, ppc=PPC, offset=OFFSET, basis=basis,
                                      scheme="flip", alpha=alpha)
    except RuntimeError:
        return None
    lam = float(np.max(np.abs(pair)))
    return float(1.0 - lam ** (2 * steps))


def evaluate(n, cr, alpha, basis):
    r = one_period(n, cr, alpha, basis)
    r["modal_rel"] = modal_loss(n, r["cr"], alpha, basis)
    return r


def scan(n, alpha, basis, cr_grid, n_refine=13, half_width=0.08):
    """Coarse log grid, then a linear refinement around each of the two minima.

    The refinement is needed because the coarse grid resolves Cr only to a few
    percent, which is the size of the scan-model agreement claimed in Table 2.
    """
    rows = [evaluate(n, cr, alpha, basis) for cr in cr_grid]
    for key in ("loss_final", "modal_rel"):
        good = [r for r in rows if not r["blown"] and r["modal_rel"] is not None]
        if not good:
            continue
        best = min(good, key=lambda r: r[key])
        for cr in np.linspace(best["cr"] * (1 - half_width),
                              best["cr"] * (1 + half_width), n_refine):
            rows.append(evaluate(n, cr, alpha, basis))
    return rows


def minimum(rows, key):
    good = [r for r in rows if not r["blown"] and r[key] is not None]
    if not good:
        return None
    best = min(good, key=lambda r: r[key])
    return dict(cr=best["cr"], value=best[key], steps=best["steps"],
                at_edge=bool(best["cr"] <= CR_MIN * 1.05 or best["cr"] >= CR_MAX * 0.95))


def main(out):
    cr_grid = np.geomspace(CR_MIN, CR_MAX, N_CR)
    summary = {"termination": "completed", "config": dict(
        ns=NS, alphas=ALPHAS, bases=BASES, Cr_min=CR_MIN, Cr_max=CR_MAX,
        n_Cr=N_CR, amp=AMP, ppc=PPC, offset=OFFSET, m=1,
        note="one period T = 1, frozen particles, staggered initial strain")}
    table, all_rows = [], []
    for basis in BASES:
        for alpha in ALPHAS:
            for n in NS:
                rows = scan(n, alpha, basis, cr_grid)
                all_rows.extend(rows)
                f = minimum(rows, "loss_final")
                g = minimum(rows, "modal_rel")
                if f is None or g is None:
                    print(f"{basis:5s} a={alpha:<6g} n={n:3d}  no admissible minimum", flush=True)
                    table.append(dict(basis=basis, alpha=alpha, n=n, final=f, modal=g))
                    continue
                c_p = 0.25 if basis == "quad" else 1.0 / 3.0
                a = 2 * (1.6 if basis == "quad" else 2.09)
                kh = 2 * math.pi / n
                model = math.sqrt((1 - alpha) * 2 * math.pi * c_p / a) / kh \
                    if alpha < 1 else None
                model_modal = math.sqrt((1 - alpha) * 2 * math.pi * c_p / (a / 2)) / kh \
                    if alpha < 1 else None
                table.append(dict(basis=basis, alpha=alpha, n=n, kh=kh,
                                  final=f, modal=g, model=model,
                                  model_modal=model_modal))
                print(f"{basis:5s} a={alpha:<6g} n={n:3d} "
                      f"final-min Cr={f['cr']:.4f} (model {model if model else float('nan'):.4f}) "
                      f"modal-min Cr={g['cr']:.4f}", flush=True)
    summary["table"] = table
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "rows.json").write_text(json.dumps(all_rows, indent=1))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    out = pathlib.Path(__file__).parent / "runs" / "crstar_scan" / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    main(out)
