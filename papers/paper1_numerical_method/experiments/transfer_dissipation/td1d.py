"""Independent 1D periodic explicit MPM (USL) with per-step energy accounting.

Schemes: PIC, APIC and FLIP-alpha (alpha = 1 is full FLIP).
Energy identity per step, for PIC and APIC:
  K(v_new) + D*K(C_new) - K(v) - D*K(C) = W - L_s - L_f
with
  L_s = 1/2 sum m w (v + C d - y)^2          scatter variance
  L_f = 1/2 sum m w (a - v_new - C_new d)^2  gather residual
  W   = dt * dot(0.5 (y + a), f)             grid work (trapezoid)
and K(C) = 1/2 sum m C^2. For FLIP the identity is not the same; the script
records the measured change and the PIC/APIC residual only.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import math

import numpy as np


def kinetic(q, m):
    return 0.5 * float(np.dot(m, q * q))


def stencil(x, n, basis):
    xp = x * n
    if basis == "quad":
        base = np.floor(xp - 0.5).astype(int)
        s = xp - base
        w = np.column_stack((0.5 * (1.5 - s) ** 2, 0.75 - (s - 1.0) ** 2, 0.5 * (s - 0.5) ** 2))
        dw = n * np.column_stack((s - 1.5, -2.0 * (s - 1.0), s - 0.5))
        nodes = base[:, None] + np.arange(3)
        D = 0.25 / n ** 2
    elif basis == "cubic":
        base = np.floor(xp).astype(int) - 1
        nodes = base[:, None] + np.arange(4)
        r = xp[:, None] - nodes
        a = np.abs(r)
        w = np.where(a < 1, 2.0 / 3.0 - r ** 2 + 0.5 * a ** 3, (2.0 - a) ** 3 / 6.0)
        dw = n * np.where(a < 1, -2.0 * r + 1.5 * r * a, -0.5 * np.sign(r) * (2.0 - a) ** 2)
        D = (1.0 / 3.0) / n ** 2
    else:
        raise ValueError(basis)
    return nodes % n, w, dw, nodes / n - x[:, None], D


def step(state, m, V0, n, dt, E, scheme, alpha, basis, advect=True):
    x, v, C, F = state
    use_c = scheme == "apic"
    idx, w, dw, d, D = stencil(x, n, basis)
    flat = idx.ravel()
    mg = np.bincount(flat, (m[:, None] * w).ravel(), minlength=n)
    mom = m[:, None] * w * (v[:, None] + (C[:, None] * d if use_c else 0.0))
    y = np.bincount(flat, mom.ravel(), minlength=n) / mg
    force = -np.bincount(flat, (V0[:, None] * E * (F - 1.0)[:, None] * F[:, None] * dw).ravel(), minlength=n)
    a = y + dt * force / mg
    v_new = np.sum(w * a[idx], axis=1)
    if scheme == "flip":
        v_new = alpha * (v + v_new - np.sum(w * y[idx], axis=1)) + (1 - alpha) * v_new
        C_new = np.zeros_like(C)
    else:
        C_new = np.sum(w * a[idx] * d, axis=1) / D if use_c else np.zeros_like(C)
    F_new = (1.0 + dt * np.sum(dw * a[idx], axis=1)) * F
    x_new = (x + dt * v_new) % 1.0 if advect else x  # advect=False: frozen particle positions
    L_s = 0.5 * float(np.sum(m[:, None] * w * (v[:, None] + (C[:, None] * d if use_c else 0.0) - y[idx]) ** 2))
    L_f = 0.5 * float(np.sum(m[:, None] * w * (a[idx] - v_new[:, None] - C_new[:, None] * d) ** 2))
    W = dt * float(np.dot(0.5 * (y + a), force))
    return (x_new, v_new, C_new, F_new), dict(L_s=L_s, L_f=L_f, W=W, D=D)


def reference(X, t, amp=0.01, kappa=2 * math.pi):
    """Exact solution of u_tt = u_xx on a periodic interval of length 1."""
    x = X + amp * np.sin(kappa * X) * np.sin(kappa * t)
    v = amp * kappa * np.sin(kappa * X) * np.cos(kappa * t)
    F = 1.0 + amp * kappa * np.cos(kappa * X) * np.sin(kappa * t)
    C = amp * kappa ** 2 * np.cos(kappa * X) * np.cos(kappa * t) / F
    return x, v, C, F


def run_case(n, steps, scheme="apic", alpha=1.0, basis="quad", offset=0.381, ppc=2, E=1.0, amp=0.01,
             advect=True):
    X = (np.arange(ppc * n) + offset) / (ppc * n)
    m = np.full(len(X), 1.0 / len(X))
    V0 = m.copy()
    state = reference(X, 0.0, amp)
    if scheme != "apic":
        state = (state[0], state[1], np.zeros_like(state[2]), state[3])
    dt = 1.0 / steps
    E0 = kinetic(state[1], m) + 0.5 * float(np.dot(V0, E * (state[3] - 1.0) ** 2))
    rows = []
    acc = dict(L_s=0.0, L_f=0.0, W=0.0)
    v2 = []
    for s in range(steps + 1):
        x, v, C, F = state
        _, vr, _, _ = reference(X, s * dt, amp)
        v2.append(kinetic(v - vr, np.full_like(m, 1.0)) * 2.0 / len(m))  # mass-weighted mean square
        if s == steps:
            break
        state, row = step(state, m, V0, n, dt, E, scheme, alpha, basis, advect)
        for k in acc:
            acc[k] += row[k]
    x, v, C, F = state
    U = 0.5 * float(np.dot(V0, E * (F - 1.0) ** 2))
    K = kinetic(v, m)
    Ka = row["D"] * kinetic(C, m)
    return dict(velocity_rms_time=math.sqrt(np.trapezoid(v2, dx=dt)),
                final_relative_change=(K + U - E0) / E0,
                L_s=acc["L_s"], L_f=acc["L_f"], W=acc["W"],
                delta_Ka=Ka - row["D"] * kinetic(reference(X, 0.0, amp)[2], m),
                delta_U=U - 0.5 * float(np.dot(V0, E * (reference(X, 0.0, amp)[3] - 1.0) ** 2)),
                E0=E0, K=K, U=U, Ka=Ka)


def full_basis(x, n):
    """Quadratic B-spline on every node of the periodic grid (independent of stencil)."""
    delta = (np.arange(n)[None, :] / n - x[:, None] + 0.5) % 1.0 - 0.5
    q = np.abs(delta * n)
    return np.where(q < 0.5, 0.75 - q * q, np.where(q < 1.5, 0.5 * (1.5 - q) ** 2, 0.0)), delta


def checks(basis="quad"):
    """Implementation checks with the r16 thresholds."""
    n = 32
    X = (np.arange(2 * n) + 0.381) / (2 * n)
    m = np.full(len(X), 1.0 / len(X))
    out = {}
    idx, w, dw, d, D = stencil(X, n, basis)
    out["moment_w"] = float(np.max(np.abs(w.sum(1) - 1)))
    out["moment_dw"] = float(np.max(np.abs(dw.sum(1))))
    out["moment_d"] = float(np.max(np.abs(np.sum(w * d, 1))))
    # all-node P2G assembly against the stencil scatter
    x, v, C, F = reference(X, 0.173)
    idx, w, dw, d, D = stencil(x, n, basis)
    mg = np.bincount(idx.ravel(), (m[:, None] * w).ravel(), minlength=n)
    y = np.bincount(idx.ravel(), (m[:, None] * w * (v[:, None] + C[:, None] * d)).ravel(), minlength=n) / mg
    if basis == "quad":
        wf, delta = full_basis(x, n)
        mgf = m @ wf
        yf = (m[:, None] * wf * (v[:, None] + C[:, None] * delta)).sum(0) / mgf
        out["all_node_p2g"] = float(max(np.max(np.abs(y - yf)), np.max(np.abs(mg - mgf))))
        eps = 1e-7
        full_dw = np.zeros((len(x), n))
        np.put_along_axis(full_dw, idx, dw, axis=1)
        fd = (full_basis(x + eps, n)[0] - full_basis(x - eps, n)[0]) / (2 * eps)
        out["derivative"] = float(np.max(np.abs(fd - full_dw)))
        # virtual work: grid force is minus the derivative of the elastic energy along F dv
        force = -np.sum((m * (F - 1.0) * F)[:, None] * full_dw, axis=0)
        direction = np.sin(4 * math.pi * np.arange(n) / n)
        variation = F * (full_dw @ direction)
        e = [0.5 * np.dot(m, (F + sg * eps * variation - 1.0) ** 2) for sg in (1, -1)]
        out["virtual_work"] = float(abs((e[0] - e[1]) / (2 * eps) + np.dot(force, direction)))
    # kinetic identity on one nonlinear step:
    # K(v') + D K(C') - K(v) - D K(C) = W - L_s - L_f
    state = reference(X, 0.173)
    D = stencil(X, n, basis)[4]
    before = kinetic(state[1], m) + D * kinetic(state[2], m)
    state, row = step(state, m, m, n, 1.0 / 512, 1.0, "apic", 1.0, basis)
    after = kinetic(state[1], m) + row["D"] * kinetic(state[2], m)
    out["identity"] = abs(after - before - row["W"] + row["L_s"] + row["L_f"])
    # rigid translation
    state = (X.copy(), np.full_like(X, 0.1), np.zeros_like(X), np.ones_like(X))
    for _ in range(128):
        state, _ = step(state, m, m, n, 1.0 / 512, 1.0, "apic", 1.0, basis)
    out["rigid"] = float(max(np.max(np.abs((state[0] - X - 0.025 + 0.5) % 1.0 - 0.5)),
                             np.max(np.abs(state[1] - 0.1)), np.max(np.abs(state[3] - 1.0))))
    # exact reference energy
    ex = []
    for t in (0.0, 0.125, 0.25, 0.5, 1.0):
        _, vr, _, Fr = reference(X, t)
        ex.append(kinetic(vr, m) + 0.5 * float(np.dot(m, (Fr - 1.0) ** 2)))
    out["energy"] = float(max(abs(np.asarray(ex) - (math.pi * 0.01) ** 2)))
    limits = dict(all_node_p2g=1e-13, derivative=2e-7, virtual_work=1e-10, identity=1e-15,
                  rigid=1e-12, energy=1e-16, moment_w=1e-14, moment_dw=1e-10, moment_d=1e-15)
    out["passed"] = all(out[k] < lim for k, lim in limits.items() if k in out)
    return out


def compare_r16(res, cases):
    """Relative differences against experiments/elastic_transfer/r1 (r16)."""
    import json
    import pathlib
    ref = json.loads((pathlib.Path(__file__).parents[1] / "elastic_transfer" / "r1" / "summary.json").read_text())
    table = {(c["n"], c["steps"]): c for c in ref["cases"]}
    rows = []
    for (n, N), r in zip(cases, res):
        c = table[(n, N)]
        cu = c["cumulative"]
        pairs = dict(velocity_L2_time=(r["velocity_rms_time"], c["velocity_L2_time"]),
                     final_change=(r["final_relative_change"], c["final_physical_relative_change"]),
                     L_s=(r["L_s"], cu["scatter_loss"]), L_f=(r["L_f"], cu["fit_loss"]),
                     delta_Ka=(r["delta_Ka"], cu["delta_auxiliary"]),
                     R_WU=(r["W"] + r["delta_U"], cu["grid_work"] + cu["delta_elastic"]))
        rel = {k: abs(a - b) / max(abs(b), 1e-300) for k, (a, b) in pairs.items()}
        rows.append(dict(n=n, steps=N, rel=rel))
    worst = max(v for row in rows for v in row["rel"].values())
    return dict(rows=rows, worst=worst, passed=worst < 1e-10)


def run_period(out, chk):
    """One-period scan: measured physical energy change against the Bloch per-step loss.

    Prediction for the linearised scheme: dE/E0 = -(1 - g^N), g from the dt = 0 Bloch
    matrix (the per-step energy factor of the acoustic pair equals g for PIC/APIC).
    Amplitude and frozen-particle runs separate geometric nonlinearity and particle
    motion from the linear transfer loss.
    """
    import json
    import bloch
    ns, Ns, amps = (32, 64, 128), (256, 512, 1024, 2048, 4096, 8192), (1e-2, 1e-3)
    rows = []
    for n in ns:
        g = bloch.zero_dt_gain(2 * math.pi / n, ppc=2, offset=0.381, basis="quad", scheme="apic")
        for N in Ns:
            pred = -(1.0 - g ** N)
            for amp in amps:
                for advect in (True, False):
                    r = run_case(n, N, amp=amp, advect=advect)
                    rel = r["final_relative_change"]
                    rows.append(dict(n=n, steps=N, Cr=n / N, amp=amp, advect=advect,
                                     disp_over_h=amp * n, one_minus_g=1.0 - g,
                                     measured_rel=rel, predicted_rel=pred, ratio=rel / pred,
                                     excess_rel=rel - pred,
                                     transfer_rel=-(r["L_s"] + r["L_f"]) / r["E0"],
                                     R_WU_rel=(r["W"] + r["delta_U"]) / r["E0"],
                                     delta_Ka_rel=r["delta_Ka"] / r["E0"]))
                    print(n, N, amp, advect, f"{rel:.4e} {pred:.4e} {rel / pred:.4f}", flush=True)
    (out / "config.json").write_text(json.dumps({"mode": "period", "n": ns, "steps": Ns, "amp": amps,
                                                 "advect": [True, False], "basis": "quad", "scheme": "apic",
                                                 "offset": 0.381, "ppc": 2, "E": 1.0}, indent=1))
    (out / "summary.json").write_text(json.dumps({"termination": "completed", "checks": chk, "rows": rows},
                                                 indent=1))


if __name__ == "__main__":
    import argparse
    import json
    import pathlib

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--cases", default="s4")
    args = ap.parse_args()
    out = pathlib.Path(__file__).parent / "runs" / "td1d" / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    if args.cases == "period":
        run_period(out, checks())
        raise SystemExit
    cases = [(32, 512), (64, 256), (64, 512), (64, 1024), (128, 512)] if args.cases == "s4" else []
    chk = checks()
    res = [run_case(n, N) for n, N in cases]
    cmp = compare_r16(res, cases) if args.cases == "s4" else None
    (out / "config.json").write_text(json.dumps({"cases": cases, "basis": "quad", "scheme": "apic",
                                                 "offset": 0.381, "ppc": 2}, indent=1))
    (out / "summary.json").write_text(json.dumps({"termination": "completed", "checks": chk,
                                                  "regression_r16": cmp, "cases": res}, indent=1))
    print(json.dumps({"checks": chk, "regression_r16": cmp}, indent=1))
