"""One-period scan of the periodic rod (step 4 of the paper-1 rewrite).

Reuses td1d.step and td1d.stencil; builds its own initial state and reference.
The initial strain is staggered by half a step behind the velocity, matching the
USL update (the strain update uses the new grid velocity, so it lags by dt/2).
A non-staggered subset is run as well, to quantify the start-up error.

Duration is one period T = 1/m, kappa = 2 pi m. Units: interval length 1, rho = E = 1.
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

NS = (16, 32, 64, 128)
MS = (1, 2, 4)
CRS = (0.9, 0.45, 0.2, 0.1, 0.05, 0.02, 0.01)
CR_OVER = 1.9          # above the stability limit of every basis/scheme pair (see /tmp/stab.py)
AMP_MAIN = 1e-3
BLOWUP = 10.0


def steps_for(n, m, cr):
    """Number of steps over one period T = 1/m at Courant number cr."""
    return max(1, round(n / (m * cr)))


def run_one(n, m, steps, scheme, alpha, basis, amp, advect, stagger, ppc=2, offset=0.381):
    kappa = 2 * math.pi * m
    X = (np.arange(ppc * n) + offset) / (ppc * n)
    mass = np.full(len(X), 1.0 / len(X))
    V0 = mass.copy()
    dt = 1.0 / (m * steps)
    _, v, C, _ = td1d.reference(X, 0.0, amp, kappa)
    F = td1d.reference(X, (0.5 * dt if stagger else 0.0), amp, kappa)[3]
    if scheme != "apic":
        C = np.zeros_like(C)
    state = (X.copy(), v, C, F)
    E0 = td1d.kinetic(v, mass) + 0.5 * float(np.dot(V0, (F - 1.0) ** 2))
    acc = dict(L_s=0.0, L_f=0.0, W=0.0)
    v2, blown, done = [], False, steps
    for s in range(steps + 1):
        vr = td1d.reference(X, s * dt, amp, kappa)[1]
        v2.append(float(np.mean((state[1] - vr) ** 2)))
        if s == steps:
            break
        if td1d.kinetic(state[1], mass) > BLOWUP * E0:
            blown, done = True, s
            break
        state, row = td1d.step(state, mass, V0, n, dt, 1.0, scheme, alpha, basis, advect)
        for k in acc:
            acc[k] += row[k]
    x, v, C, F = state
    K = td1d.kinetic(v, mass)
    U = 0.5 * float(np.dot(V0, (F - 1.0) ** 2))
    Ka = row["D"] * td1d.kinetic(C, mass) if done else float("nan")
    return dict(final_rel=(K + U - E0) / E0, transfer_rel=-(acc["L_s"] + acc["L_f"]) / E0,
                W_rel=acc["W"] / E0, Ka_rel=Ka / E0,
                velocity_rms=math.sqrt(float(np.trapezoid(v2[:done + 1], dx=dt))) / (amp * kappa),
                blown=blown, steps_done=done)


def cases():
    """Yield the scan grid. Frozen, amp 1e-3 is the main set; the rest are controls."""
    for basis in ("quad", "cubic"):
        for scheme, alpha in (("pic", 1.0), ("apic", 1.0), ("flip", 1.0), ("flip", 0.99), ("flip", 0.95)):
            for n in NS:
                for m in MS:
                    for cr in CRS + (CR_OVER,):
                        yield dict(n=n, m=m, cr_target=cr, scheme=scheme, alpha=alpha, basis=basis,
                                   amp=AMP_MAIN, advect=False, stagger=True)
    for scheme in ("pic", "apic"):                       # advection control
        for n in NS:
            for cr in CRS:
                yield dict(n=n, m=1, cr_target=cr, scheme=scheme, alpha=1.0, basis="quad",
                           amp=AMP_MAIN, advect=True, stagger=True)
    for n in NS:                                         # finite-amplitude control
        for cr in CRS:
            yield dict(n=n, m=1, cr_target=cr, scheme="apic", alpha=1.0, basis="quad",
                       amp=1e-2, advect=True, stagger=True)
    for n in NS:                                         # no-stagger control
        for cr in CRS:
            yield dict(n=n, m=1, cr_target=cr, scheme="apic", alpha=1.0, basis="quad",
                       amp=AMP_MAIN, advect=False, stagger=False)


def main(out):
    rows = []
    gain_cache = {}
    for c in cases():
        N = steps_for(c["n"], c["m"], c["cr_target"])
        kh = 2 * math.pi * c["m"] / c["n"]
        key = (c["basis"], c["scheme"], c["alpha"], round(kh, 12))
        if key not in gain_cache and c["scheme"] != "flip":
            gain_cache[key] = bloch.zero_dt_gain(kh, ppc=2, offset=0.381, basis=c["basis"], scheme=c["scheme"])
        r = run_one(c["n"], c["m"], N, c["scheme"], c["alpha"], c["basis"], c["amp"], c["advect"], c["stagger"])
        g = gain_cache.get(key)
        pred = -(1.0 - g ** N) if g is not None else None
        rows.append({**c, "steps": N, "Cr": c["n"] / (c["m"] * N), "kh": kh,
                     "one_minus_g": (1.0 - g) if g is not None else None, "predicted_rel": pred, **r})
        print(f'{c["basis"]:5s} {c["scheme"]:4s} a={c["alpha"]:.2f} n={c["n"]:4d} m={c["m"]} '
              f'N={N:6d} Cr={c["n"]/(c["m"]*N):.4f} adv={int(c["advect"])} stg={int(c["stagger"])} '
              f'amp={c["amp"]:.0e} rel={r["final_rel"]:+.3e} vrms={r["velocity_rms"]:.3e} '
              f'{"BLOWN" if r["blown"] else ""}', flush=True)
    (out / "config.json").write_text(json.dumps(
        {"ns": NS, "m": MS, "Cr_targets": CRS, "Cr_over_limit": CR_OVER, "amp_main": AMP_MAIN,
         "ppc": 2, "offset": 0.381, "duration": "one period T=1/m",
         "stagger": "strain initialised at t = dt/2"}, indent=1))
    (out / "summary.json").write_text(json.dumps(
        {"termination": "completed", "rows": rows}, indent=1))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    out = pathlib.Path(__file__).parent / "runs" / "period_scan" / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    main(out)
