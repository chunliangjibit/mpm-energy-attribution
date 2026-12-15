"""Bloch (von Neumann) analysis of one linearised explicit MPM step, 1D periodic.

Units: h = 1, rho = 1, E = 1, so c = 1 and the Courant number is Cr = dt.
Particles are frozen at x = (k + o)/ppc (small-amplitude limit).
Particle state per sub-position q: (v_q, C_q, eps_q), eps = F - 1.
Step (USL, same order as run_transfer_audit.py):
  P2G  y = sum m w (v + C d) / mg,  f = -sum V0 E eps dw
  grid a = y + dt f / mg
  G2P  v' = sum w a (PIC/APIC) or alpha*(v + sum w (a - y)) + (1-alpha)*sum w a (FLIP-alpha)
       C' = sum w a d / D (APIC only), eps' = eps + dt sum dw a
For an eigenmode the quadratic physical energy scales exactly by |lambda|^2 per step.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np


def stencil(s, basis):
    """Nodes, weights, derivatives (per h) and offsets d = node - s for a particle at s (h = 1)."""
    if basis == "quad":
        base = int(np.floor(s - 0.5))
        t = s - base
        w = np.array([0.5 * (1.5 - t) ** 2, 0.75 - (t - 1.0) ** 2, 0.5 * (t - 0.5) ** 2])
        dw = np.array([t - 1.5, -2.0 * (t - 1.0), t - 0.5])
        nodes = base + np.arange(3)
        D = 0.25
    elif basis == "cubic":
        base = int(np.floor(s)) - 1
        nodes = base + np.arange(4)
        r = s - nodes
        a = np.abs(r)
        w = np.where(a < 1, 2.0 / 3.0 - a ** 2 + 0.5 * a ** 3, (2.0 - a) ** 3 / 6.0)
        # dN/ds where r = s - node
        dNda = np.where(a < 1, -2.0 * a + 1.5 * a ** 2, -0.5 * (2.0 - a) ** 2)
        dw = dNda * np.sign(r)
        D = 1.0 / 3.0
    else:
        raise ValueError(basis)
    return nodes, w, dw, nodes - s, D


def step_matrix(kappa, dt, ppc=2, offset=0.5, basis="quad", scheme="apic", alpha=1.0):
    """Return the 3ppc x 3ppc amplification matrix and the particle positions."""
    xs = (np.arange(ppc) + offset) / ppc
    m = 1.0 / ppc
    V0 = 1.0 / ppc
    sts = [stencil(x, basis) for x in xs]
    D = sts[0][4]
    nq = ppc
    # Row vectors mapping particle state -> grid Bloch amplitude at node 0.
    rv = np.zeros(nq, complex)
    rc = np.zeros(nq, complex)
    re = np.zeros(nq, complex)
    mg = 0.0
    for q, (nodes, w, dw, d, _) in enumerate(sts):
        ph = np.exp(-1j * kappa * nodes)
        rv[q] = np.sum(m * w * ph)
        rc[q] = np.sum(m * w * d * ph)
        re[q] = -np.sum(V0 * dw * ph)
        mg += m * np.sum(w)
    # Column vectors mapping grid amplitude -> particle values.
    cv = np.array([np.sum(w * np.exp(1j * kappa * nodes)) for nodes, w, dw, d, _ in sts])
    cc = np.array([np.sum(w * d * np.exp(1j * kappa * nodes)) / D for nodes, w, dw, d, _ in sts])
    ce = np.array([np.sum(dw * np.exp(1j * kappa * nodes)) for nodes, w, dw, d, _ in sts])
    use_c = scheme == "apic"
    Yrow = np.concatenate([rv, rc if use_c else np.zeros(nq), np.zeros(nq)]) / mg
    Arow = Yrow + dt * np.concatenate([np.zeros(2 * nq), re]) / mg
    n3 = 3 * nq
    M = np.zeros((n3, n3), complex)
    I = np.eye(n3)
    if scheme in ("pic", "apic"):
        M[:nq] = np.outer(cv, Arow)
    elif scheme == "flip":
        M[:nq] = alpha * (I[:nq] + np.outer(cv, Arow - Yrow)) + (1 - alpha) * np.outer(cv, Arow)
    else:
        raise ValueError(scheme)
    if use_c:
        M[nq:2 * nq] = np.outer(cc, Arow)
    M[2 * nq:] = I[2 * nq:] + dt * np.outer(ce, Arow)
    return M, xs


def acoustic_pair(kappa, dt, **kw):
    """The two acoustic eigenvalues (right- and left-going) of one step.

    Excluded: |lambda| < 1e-10 (null space of the rank-deficient transfer),
    |lambda - 1| < 1e-10 (strain or affine states the grid does not see, ppc >= 3),
    and for FLIP-alpha the real eigenvalue closest to alpha (particle-velocity
    memory). The remaining two form the acoustic pair. At small Cr the pair can be
    real (overdamped); its determinant is the per-step energy factor in both regimes.
    """
    M, _ = step_matrix(kappa, dt, **kw)
    lam = np.linalg.eigvals(M)
    keep = lam[(np.abs(lam) > 1e-10) & (np.abs(lam - 1.0) > 1e-10)]
    if kw.get("scheme") == "flip":
        real = np.where(np.abs(keep.imag) < 1e-12)[0]
        if len(keep) == 3 and len(real) >= 1:
            j = real[np.argmin(np.abs(keep[real] - kw.get("alpha", 1.0)))]
            keep = np.delete(keep, j)
    if len(keep) != 2:
        raise RuntimeError(f"acoustic pair not isolated at kh={kappa}, Cr={dt}, {kw}: {lam}")
    return keep, lam


def mode_summary(kappa, dt, **kw):
    pair, _ = acoustic_pair(kappa, dt, **kw)
    det = complex(pair[0] * pair[1])
    oscillatory = bool(np.max(np.abs(pair.imag)) > 1e-12)
    out = {"pair_det_real": det.real, "pair_det_imag": det.imag,
           "loss_det": 1.0 - det.real, "oscillatory": oscillatory}
    if oscillatory:
        lam = pair[np.argmin(pair.imag)]  # right-going wave e^{i(kx - wt)}
        out["loss_per_step"] = 1.0 - abs(lam) ** 2
        out["phase_ratio"] = -np.angle(lam) / (kappa * dt)
    else:
        out["loss_per_step"] = None
        out["phase_ratio"] = None
        out["slow_mode_loss"] = 1.0 - np.max(np.abs(pair)) ** 2
    return out


def zero_dt_gain(kappa, **kw):
    """Velocity gain g(kappa) of the frozen transfer, read off the dt = 0 step matrix.

    At dt = 0 the spectrum is {1 (strain subspace), 0 (affine subspace for PIC and
    FLIP), g}. g is the single remaining real eigenvalue.
    """
    M, _ = step_matrix(kappa, 0.0, **kw)
    lam = np.linalg.eigvals(M)
    rest = lam[(np.abs(lam) > 1e-10) & (np.abs(lam - 1.0) > 1e-10)]
    if len(rest) != 1 or np.max(np.abs(rest.imag)) > 1e-12:
        raise RuntimeError(f"expected one real gain eigenvalue, got {rest}")
    return float(rest[0].real)


if __name__ == "__main__":
    import argparse
    import json
    import pathlib

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    out = pathlib.Path(__file__).parent / "runs" / "bloch" / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    cfg = {"kh": [2 * np.pi / n for n in (16, 32, 64, 128)],
           "Cr": [1e-4, 1e-2, 0.0625, 0.125, 0.25, 0.5, 0.75],
           "cases": [dict(scheme="apic", ppc=2, offset=0.5, basis="quad"),
                     dict(scheme="apic", ppc=2, offset=0.381, basis="quad"),
                     dict(scheme="pic", ppc=2, offset=0.5, basis="quad"),
                     dict(scheme="flip", alpha=0.99, ppc=2, offset=0.5, basis="quad"),
                     dict(scheme="apic", ppc=2, offset=0.5, basis="cubic"),
                     dict(scheme="apic", ppc=3, offset=0.5, basis="quad"),
                     dict(scheme="apic", ppc=4, offset=0.5, basis="quad")]}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    rows = []
    for case in cfg["cases"]:
        for kh in cfg["kh"]:
            for cr in cfg["Cr"]:
                r = mode_summary(kh, cr, **case)
                rows.append({**case, "kh": kh, "Cr": cr, **r})

    # Check 1: dt = 0 gain eigenvalue equals the exact rational kernel of
    # constants.py, g(k) = sum_i A_i cos(k i), where a matching case exists.
    from fractions import Fraction
    const = json.loads((pathlib.Path(__file__).parent / "runs" / "constants" / "r1"
                        / "summary.json").read_text())
    kern = {}
    for c in const["rows"]:
        A = c["kernel"]
        if isinstance(A, str):
            import ast
            A = ast.literal_eval(A)
        kern[c["label"]] = {int(i): float(Fraction(a)) for i, a in A.items()}

    def label(case):
        o = Fraction(case["offset"]).limit_denominator(1000)
        return f'{case["basis"]} ppc={case["ppc"]} o={o} {case["scheme"].upper()}'

    gain_check = []
    for case in cfg["cases"]:
        if case["scheme"] == "flip":
            continue
        for kh in cfg["kh"]:
            g_mat = zero_dt_gain(kh, **case)
            lab = label(case)
            if lab in kern and abs(case["offset"] - float(Fraction(case["offset"]).limit_denominator(1000))) < 1e-15:
                g_ex = sum(a * np.cos(kh * i) for i, a in kern[lab].items())
                gain_check.append({"label": lab, "kh": kh, "g_matrix": g_mat, "g_exact": g_ex,
                                   "abs_diff": abs(g_mat - g_ex),
                                   "rel_diff_loss": abs(g_mat - g_ex) / abs(1.0 - g_ex)})

    # Check 2: for PIC and APIC the acoustic-pair determinant equals g at every Cr
    # (energy factor per step independent of Cr; SPEC.md Cr -> 0 check, rel < 1e-3).
    det_check = []
    for case in cfg["cases"]:
        if case["scheme"] == "flip":
            continue
        for kh in cfg["kh"]:
            g = zero_dt_gain(kh, **case)
            for r in rows:
                if all(r[k] == v for k, v in case.items()) and r["kh"] == kh:
                    det_check.append({**case, "kh": kh, "Cr": r["Cr"], "one_minus_g": 1.0 - g,
                                      "abs_diff": abs(r["pair_det_real"] - g),
                                      "rel_diff_loss": abs(r["loss_det"] - (1.0 - g)) / (1.0 - g),
                                      "det_imag": abs(r["pair_det_imag"])})

    checks = {
        "gain_vs_constants_n": len(gain_check),
        "gain_vs_constants_worst_abs": max(c["abs_diff"] for c in gain_check),
        "gain_vs_constants_worst_rel_loss": max(c["rel_diff_loss"] for c in gain_check),
        "det_eq_g_n": len(det_check),
        "det_eq_g_worst_abs": max(c["abs_diff"] for c in det_check),
        "det_eq_g_worst_rel_loss": max(c["rel_diff_loss"] for c in det_check),
        "det_imag_worst": max(c["det_imag"] for c in det_check),
        "overdamped_rows": [{k: r[k] for k in ("scheme", "basis", "ppc", "offset", "kh", "Cr")}
                            for r in rows if not r["oscillatory"]],
    }
    checks["passed"] = bool(checks["gain_vs_constants_n"] > 0
                            and checks["gain_vs_constants_worst_rel_loss"] < 1e-3
                            and checks["det_eq_g_worst_rel_loss"] < 1e-3)
    (out / "summary.json").write_text(json.dumps(
        {"termination": "completed", "checks": checks, "rows": rows,
         "gain_check": gain_check, "det_check": det_check}, indent=1))
    print(json.dumps({k: v for k, v in checks.items() if k != "overdamped_rows"}, indent=1))
    print("overdamped rows:", len(checks["overdamped_rows"]))
