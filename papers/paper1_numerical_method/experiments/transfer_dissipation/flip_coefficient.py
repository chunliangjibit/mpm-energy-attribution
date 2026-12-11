"""Coefficient a of the one-period FLIP loss, l = a Cr (kappa h)^3, resolved in kappa h.

The form is the Cr -> 0 limit of the two-term model. At finite Cr the measured
coefficient falls, and the fall is a property of Cr, not of kappa h: at fixed
kappa h the value drops from the Cr -> 0 limit as Cr grows. This script separates
the two by fitting, at each n, a on the smallest available Cr, and by listing the
coefficient across the whole Cr range at fixed n.

Reuses td1d.step (alpha = 1, frozen particles, amplitude 1e-3, staggered strain).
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

NS = (8, 16, 32, 64, 128)
BASES = ("quad", "cubic")
BASIS_CUR = "quad"
N_MULT = (4, 8, 16, 32, 64, 128)   # steps per period as multiples of n
AMP = 1e-3
PPC, OFFSET = 2, 0.381


def one_period(n, steps, basis):
    kappa = 2 * math.pi
    X = (np.arange(PPC * n) + OFFSET) / (PPC * n)
    mass = np.full(len(X), 1.0 / len(X))
    V0 = mass.copy()
    dt = 1.0 / steps
    _, v, C, _ = td1d.reference(X, 0.0, AMP, kappa)
    F = td1d.reference(X, 0.5 * dt, AMP, kappa)[3]
    state = (X.copy(), v, np.zeros_like(C), F)
    E0 = td1d.kinetic(v, mass) + 0.5 * float(np.dot(V0, (F - 1.0) ** 2))
    blown = False
    for _ in range(steps):
        if td1d.kinetic(state[1], mass) > 10.0 * E0:
            blown = True
            break
        state, _row = td1d.step(state, mass, V0, n, dt, 1.0, "flip", 1.0, basis, False)
    x, v, C, F = state
    rel = (td1d.kinetic(v, mass) + 0.5 * float(np.dot(V0, (F - 1.0) ** 2)) - E0) / E0
    return -rel, -math.log(max(1e-300, 1.0 + rel)), blown


def modal_factor(n, Cr):
    """One-period modal factor 1 - |lambda|^{2N} of the same linearized FLIP step."""
    steps = max(1, int(round(n / Cr)))
    try:
        pair, _ = bloch.acoustic_pair(2 * math.pi / n, Cr, ppc=PPC, offset=OFFSET,
                                      basis=BASIS_CUR, scheme="flip", alpha=1.0)
    except RuntimeError:
        return None
    return float(1.0 - float(np.max(np.abs(pair))) ** (2 * steps))


def main(out):
    rows = []
    for basis in BASES:
        for n in NS:
            kh = 2 * math.pi / n
            for mult in N_MULT:
                steps = mult * n
                Cr = n / steps
                loss, logloss, blown = one_period(n, steps, basis)
                global BASIS_CUR
                BASIS_CUR = basis
                mod = None if blown else modal_factor(n, Cr)
                a = logloss / (Cr * kh ** 3) if not blown else float("nan")
                a_mod = (mod / (Cr * kh ** 3)) if mod is not None else float("nan")
                rows.append(dict(basis=basis, n=n, kh=kh, steps=steps, Cr=Cr,
                                 loss=loss, logloss=logloss, a=a,
                                 modal=mod, a_modal=a_mod, blown=blown))
                print(f"{basis:5s} n={n:3d} kh={kh:.3f} N={steps:5d} Cr={Cr:.4f} "
                      f"loss={loss:+.3e} a={a:.3f} modal_a={a_mod:.3f}", flush=True)
    lim = {}
    for basis in BASES:
        sel = [r for r in rows if r["basis"] == basis and r["Cr"] == min(
            q["Cr"] for q in rows if q["basis"] == basis)]
        ref = np.polyfit([r["kh"] ** 2 for r in sel], [r["a"] for r in sel], 1)
        refm = np.polyfit([r["kh"] ** 2 for r in sel], [r["a_modal"] for r in sel], 1)
        lim[basis] = dict(kh_small=float(ref[1]), kh2_slope=float(ref[0]),
                          modal_kh_small=float(refm[1]), modal_kh2_slope=float(refm[0]),
                          n_kh=len(sel))
    summary = dict(
        termination="completed",
        config=dict(ns=NS, bases=BASES, N_mult=N_MULT, amp=AMP, ppc=PPC,
                    offset=OFFSET, alpha=1.0, scheme="flip", advect=False,
                    note="one period T=1, staggered initial strain, frozen particles"),
        cr_zero_limit=lim,
        rows=rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    out = pathlib.Path(__file__).parent / "runs" / "flip_coefficient" / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    main(out)
