"""FLIP (alpha = 1) increment loss against the overwriting PIC/APIC transfer loss.

Explicit USL, lumped grid mass, C = 0. With Delta a_i = a_i - y_i = dt f_i / m_i and
Delta v_p = sum_i w_ip Delta a_i, the particle kinetic energy obeys exactly
  K(v') - K(v) = W - L_inc,
  L_inc = 1/2 sum_p m_p sum_i w_ip (Delta a_i - Delta v_p)^2
        = 1/2 Delta a . (M_lumped - M_cons) Delta a,   M_cons,ij = sum_p m_p w_ip w_jp,
using sum_i w_ip = 1 and sum_p m_p w_ip v_p = m_i y_i. This is the explicit counterpart of
Love & Sulsky (2006), Eq. (50): the loss is quadratic in the increment, so O(dt^2) per step.
The PIC/APIC loss L_s + L_f is quadratic in v itself and does not vanish as dt -> 0.

Checks: per-step identity, equality with the consistent-mass quadratic form, exact dt^2
scaling. Scans: per-step loss against n at fixed state; one-period loss against N.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import pathlib

import numpy as np

import td1d


def increment_loss(state, m, V0, n, dt, E, basis, quad_form=True):
    """L_inc for one FLIP step from `state`, and the consistent-mass form for checking."""
    x, v, C, F = state
    idx, w, dw, d, D = td1d.stencil(x, n, basis)
    flat = idx.ravel()
    mg = np.bincount(flat, (m[:, None] * w).ravel(), minlength=n)
    force = -np.bincount(flat, (V0[:, None] * E * (F - 1.0)[:, None] * F[:, None] * dw).ravel(), minlength=n)
    da = dt * force / mg
    dv = np.sum(w * da[idx], axis=1)
    L_inc = 0.5 * float(np.sum(m[:, None] * w * (da[idx] - dv[:, None]) ** 2))
    if not quad_form:
        return L_inc, None
    Mc = np.zeros((n, n))
    for k in range(idx.shape[1]):
        for l in range(idx.shape[1]):
            np.add.at(Mc, (idx[:, k], idx[:, l]), m * w[:, k] * w[:, l])
    quad = 0.5 * float(da @ (np.diag(mg) - Mc) @ da)
    return L_inc, quad


def setup(n, ppc=2, offset=0.381, amp=0.01, t0=0.0, scheme="flip"):
    X = (np.arange(ppc * n) + offset) / (ppc * n)
    m = np.full(len(X), 1.0 / len(X))
    st = td1d.reference(X, t0, amp)
    if scheme != "apic":
        st = (st[0], st[1], np.zeros_like(st[2]), st[3])
    return X, m, m.copy(), st


def checks(basis="quad"):
    rng = np.random.default_rng(7)
    n, P, E = 16, 37, 1.3
    x = rng.random(P)
    m = 0.5 + rng.random(P)
    V0 = 0.5 + rng.random(P)
    st = (x, rng.standard_normal(P), np.zeros(P), 1.0 + 0.1 * rng.standard_normal(P))
    out = {}
    for dt in (1e-2, 1e-3):
        new, row = td1d.step(st, m, V0, n, dt, E, "flip", 1.0, basis)
        L_inc, quad = increment_loss(st, m, V0, n, dt, E, basis)
        lhs = td1d.kinetic(new[1], m) - td1d.kinetic(st[1], m)
        rhs = row["W"] - L_inc
        scale = max(abs(lhs), abs(row["W"]), L_inc)
        # r1 used only identity_rel (scale of the increments) with a 1e-12 threshold and failed at
        # dt = 1e-3 (1.6e-12): Delta K is a difference of two O(1) kinetic energies, so its round-off
        # is eps * K, not eps * Delta K.  From r2 the pass criterion uses the K scale.
        out[f"dt={dt:g}"] = dict(identity_rel=abs(lhs - rhs) / scale,
                                 identity_rel_K=abs(lhs - rhs) / td1d.kinetic(st[1], m),
                                 quad_form_rel=abs(L_inc - quad) / L_inc, L_inc=L_inc)
    r = out["dt=0.01"]["L_inc"] / out["dt=0.001"]["L_inc"]
    worst_id = max(o["identity_rel_K"] for o in out.values())
    worst_q = max(o["quad_form_rel"] for o in out.values())
    return dict(cases=out, dt2_ratio=r, worst_identity=worst_id, worst_quad=worst_q,
                passed=bool(worst_id < 1e-12 and worst_q < 1e-12 and abs(r / 100.0 - 1.0) < 1e-12))


def flip_period(n, steps, amp):
    """One period of FLIP (alpha = 1), grid fixed; split Delta E into -sum L_inc and sum W + Delta U."""
    _, m, V0, st = setup(n, amp=amp, scheme="flip")
    dt = 1.0 / steps
    U = lambda F: 0.5 * float(np.dot(V0, (F - 1.0) ** 2))
    E0 = td1d.kinetic(st[1], m) + U(st[3])
    U0, L, W, worst = U(st[3]), 0.0, 0.0, 0.0
    for _ in range(steps):
        Li = increment_loss(st, m, V0, n, dt, 1.0, "quad", False)[0]
        new, row = td1d.step(st, m, V0, n, dt, 1.0, "flip", 1.0, "quad", advect=False)
        dK = td1d.kinetic(new[1], m) - td1d.kinetic(st[1], m)
        worst = max(worst, abs(dK - row["W"] + Li) / E0)
        L, W, st = L + Li, W + row["W"], new
    E1 = td1d.kinetic(st[1], m) + U(st[3])
    return dict(rel=(E1 - E0) / E0, inc_rel=-L / E0, time_rel=(W + U(st[3]) - U0) / E0,
                identity_worst=worst)


def main(out):
    ns, Ns, amps = (32, 64, 128), (256, 512, 1024, 2048, 4096, 8192), (1e-2, 1e-3)
    chk = checks()
    rows = []
    for n in ns:
        for amp in amps:
            for scheme in ("flip", "pic", "apic"):
                _, m, V0, st = setup(n, amp=amp, t0=0.125, scheme=scheme)
                for dt in (1.0 / 256, 1.0 / 1024, 1.0 / 4096):
                    _, row = td1d.step(st, m, V0, n, dt, 1.0, scheme, 1.0, "quad", advect=False)
                    rows.append(dict(kind="step", n=n, amp=amp, scheme=scheme, dt=dt,
                                     L_s=row["L_s"], L_f=row["L_f"],
                                     L_inc=increment_loss(st, m, V0, n, dt, 1.0, "quad", False)[0]))
            for N in Ns:
                f = flip_period(n, N, amp)
                r = td1d.run_case(n, N, scheme="apic", amp=amp, advect=False)
                rows.append(dict(kind="period", n=n, steps=N, Cr=n / N, amp=amp, **f,
                                 apic_rel=r["final_relative_change"],
                                 apic_transfer_rel=-(r["L_s"] + r["L_f"]) / r["E0"]))
                print(n, N, amp, f"{f['rel']:.4e} {f['inc_rel']:.4e} {f['time_rel']:.4e}",
                      f'{r["final_relative_change"]:.4e}', flush=True)
    (out / "config.json").write_text(json.dumps(
        {"schemes": ["flip", "pic", "apic"], "n": ns, "steps": Ns, "amp": amps,
         "basis": "quad", "ppc": 2, "offset": 0.381, "advect": False, "alpha": 1.0}, indent=1))
    (out / "summary.json").write_text(json.dumps(
        {"termination": "completed", "checks": chk, "rows": rows}, indent=1))
    print(json.dumps(chk, indent=1))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    out = pathlib.Path(__file__).parent / "runs" / "flip_increment" / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    main(out)
