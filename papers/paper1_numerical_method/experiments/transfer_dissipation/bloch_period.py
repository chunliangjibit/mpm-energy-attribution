"""One-period propagation of the linear Bloch step (bloch.step_matrix), 1D periodic.

Question: td1d r3 (amp = 1e-3, frozen and advected) loses more energy over one
period than -(1 - g^N) at large Cr. Is this linear, and what is it?

Method: start from the td1d reference state at t = 0 (v = sin(2 pi X), C = d v/dx,
eps = 0; particles frozen), apply the step matrix N times, and record the physical
energy K + U (APIC affine energy excluded, as in td1d measured_rel).

Exact decomposition (r2). With M = V diag(lam) V^-1, c = V^-1 s0 and the K + U Gram
matrix G = V^H P V / (4 ppc) (P selects v and eps), E_N = (lam^N c)^H G (lam^N c).
Split the modes into the acoustic pair {i, j} (Im lam_i > 0, |lam_i| = |lam_j|,
|lam|^2 = g) and the rest B. The B components either decay or carry zero
coefficient, so after N steps only the acoustic block survives, and

  excess = rel - (-(1 - g^N)) = -g^N beta + g^N 2 Re[gamma (ph - 1)],
  beta  = (E0 - E0_acoustic) / E0   (t = 0 cross and B-B terms),
  gamma = conj(c_i) c_j G_ij / E0,  ph = conj(lam_i)^N lam_j^N / g^N.

The acoustic pair is not orthogonal in the K + U metric. Numerically,
Re gamma ~ -(kh)^2/16, independent of dt, and Im gamma ~ omega dt/4 - (1-g)/(4 omega dt)
(USL is symplectic Euler: eps lags v by about omega dt/2). With the phase lag
delta = 2 pi - N arg(lam_i), ph = exp(2 i delta), and the closed form is

  excess_closed = -g^N beta + g^N [ -4 Re gamma sin^2 delta - 2 Im gamma sin 2 delta ]

with the fitted gamma above. The r1 model -omega dt sin(delta) cos(delta) kept only
the omega dt/4 part of Im gamma; r1 failed its check 2 for that reason.
Units as bloch.py: h = 1 per cell in the matrix, period 1, omega = 2 pi.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import pathlib

import numpy as np

import bloch

KW = dict(ppc=2, offset=0.381, basis="quad", scheme="apic")
OMEGA = 2 * math.pi


def initial_state(n, ppc, offset):
    """Bloch amplitudes of the td1d reference state (v = sin 2 pi X) at t = 0."""
    kh = 2 * np.pi / n
    xq = (np.arange(ppc) + offset) / ppc
    ph = np.exp(1j * kh * xq)
    v = -1j * ph                    # sin(theta) = Re(-i e^{i theta})
    C = OMEGA * (1.0 / n) * ph      # C * h, matching the d offsets in h = 1 units
    return np.concatenate([v, C, np.zeros(ppc, complex)])


def phys_energy(s, ppc):
    m = 1.0 / ppc
    v, e = s[:ppc], s[2 * ppc:]
    return 0.25 * m * float(np.sum(np.abs(v) ** 2) + np.sum(np.abs(e) ** 2))


def non_acoustic_fraction(M, s0, ppc, pair):
    """Physical energy fraction of s0 outside the acoustic eigenvectors."""
    lam, V = np.linalg.eig(M)
    coef = np.linalg.solve(V, s0)
    idx = [int(np.argmin(np.abs(lam - p))) for p in pair]
    s_ac = V[:, idx] @ coef[idx]
    return phys_energy(s0 - s_ac, ppc) / phys_energy(s0, ppc)


def gram(V, ppc):
    """K + U Gram matrix of the eigenvector columns (same weights as phys_energy)."""
    P = np.zeros(3 * ppc)
    P[:ppc] = 1.0
    P[2 * ppc:] = 1.0
    return 0.25 * (1.0 / ppc) * (V.conj().T * P) @ V


def decompose(M, s0, ppc, pair, N):
    """Exact eigen/Gram decomposition of E_N / E0 - 1 and the acoustic-pair terms."""
    lam, V = np.linalg.eig(M)
    c = np.linalg.solve(V, s0)
    G = gram(V, ppc)
    i, j = sorted([int(np.argmin(np.abs(lam - p))) for p in pair], key=lambda t: -lam[t].imag)
    A = [i, j]
    E0 = float(np.real(c.conj() @ G @ c))
    cN = c * lam ** N
    rel = float(np.real(cN.conj() @ G @ cN)) / E0 - 1.0
    aa0 = float(np.real(c[A].conj() @ G[np.ix_(A, A)] @ c[A])) / E0
    gN = abs(lam[i]) ** (2 * N)
    gam = complex(np.conj(c[i]) * c[j] * G[i, j] / E0)
    ph = complex(np.conj(lam[i]) ** N * lam[j] ** N / gN)
    beta = 1.0 - aa0
    two_mode = -gN * beta + gN * 2.0 * float(np.real(gam * (ph - 1.0)))
    delta = 2 * math.pi - N * float(np.angle(lam[i]))
    return dict(decomp_rel=rel, beta=beta, gamma_re=gam.real, gamma_im=gam.imag,
                gN=gN, delta=delta, two_mode_excess=two_mode,
                arg_i=float(np.angle(lam[i])), arg_j=float(np.angle(lam[j])))


def main(out):
    here = pathlib.Path(__file__).parent
    r3 = {(r["n"], r["steps"], r["amp"], r["advect"]): r for r in
          json.loads((here / "runs" / "td1d" / "r3" / "summary.json").read_text())["rows"]}
    cfg = {"case": KW, "ns": [32, 64, 128], "Ns": [256, 512, 1024, 2048, 4096, 8192],
           "source_td1d": "runs/td1d/r3",
           "closed_form": "Re gamma = -(kh)^2/16, Im gamma = omega dt/4 - (1-g)/(4 omega dt)",
           "closed_form_error_scale": "g^N ((kh)^2/4 + omega dt/2 + (1-g)/(2 omega dt))"}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    rows = []
    for n in cfg["ns"]:
        kh = 2 * np.pi / n
        g = bloch.zero_dt_gain(kh, **KW)
        for N in cfg["Ns"]:
            cr = n / N
            wdt = OMEGA / N
            M, _ = bloch.step_matrix(kh, cr, **KW)
            pair, _ = bloch.acoustic_pair(kh, cr, **KW)
            ms = bloch.mode_summary(kh, cr, **KW)
            s = initial_state(n, KW["ppc"], KW["offset"])
            s0 = s.copy()
            E0 = phys_energy(s, KW["ppc"])
            E = np.empty(N + 1)
            E[0] = E0
            for k in range(N):
                s = M @ s
                E[k + 1] = phys_energy(s, KW["ppc"])
            lin_rel = E[-1] / E0 - 1.0
            pred = -(1.0 - g ** N)
            exc = lin_rel - pred
            d = decompose(M, s0, KW["ppc"], pair, N)
            re_fit = -kh * kh / 16.0
            im_fit = wdt / 4.0 - (1.0 - g) / (4.0 * wdt)
            sd = math.sin(d["delta"])
            closed = -d["gN"] * d["beta"] + d["gN"] * (-4 * re_fit * sd * sd
                                                       - 2 * im_fit * math.sin(2 * d["delta"]))
            scale = d["gN"] * (kh * kh / 4 + wdt / 2 + (1.0 - g) / (2 * wdt))
            r1_model = -wdt * math.sin(OMEGA * (1 - ms["phase_ratio"])) * math.cos(OMEGA * (1 - ms["phase_ratio"]))
            norm = E[1:] / (E0 * g ** np.arange(1, N + 1))
            tf = r3[(n, N, 0.001, False)]
            ta = r3[(n, N, 0.001, True)]
            rows.append(dict(
                n=n, steps=N, Cr=cr, one_minus_g=1.0 - g, phase_ratio=ms["phase_ratio"],
                linear_rel=lin_rel, predicted_rel=pred, linear_excess=exc,
                decomp_rel=d["decomp_rel"], decomp_residual=d["decomp_rel"] - lin_rel,
                beta=d["beta"], beta_n4=d["beta"] * n ** 4,
                gamma_re=d["gamma_re"], gamma_re_fit=re_fit, gamma_re_ratio=d["gamma_re"] / re_fit,
                gamma_im=d["gamma_im"], gamma_im_fit=im_fit,
                delta=d["delta"], arg_i=d["arg_i"], arg_j=d["arg_j"],
                two_mode_excess=d["two_mode_excess"], two_mode_residual=d["two_mode_excess"] - exc,
                closed_excess=closed, closed_scale=scale, closed_err_scaled=abs(closed - exc) / scale,
                r1_model_excess=r1_model,
                osc_p2p=float(norm.max() - norm.min()), omega_dt=wdt,
                non_acoustic_fraction=non_acoustic_fraction(M, s0, KW["ppc"], pair),
                td1d_frozen_rel=tf["measured_rel"], td1d_advected_rel=ta["measured_rel"],
                td1d_frozen_excess=tf["excess_rel"], td1d_advected_excess=ta["excess_rel"]))
    # Check 1: linear propagation reproduces td1d frozen, amp 1e-3 (nonlinear residual).
    c1 = max(abs(r["linear_rel"] - r["td1d_frozen_rel"]) / abs(r["td1d_frozen_rel"]) for r in rows)
    # Check 2: exact Gram decomposition equals step-by-step propagation (round-off
    # accumulated over up to 8192 matrix applications).
    c2 = max(abs(r["decomp_residual"]) for r in rows)
    # Check 3: acoustic two-mode formula with exact beta, gamma reproduces the excess.
    c3 = max(abs(r["two_mode_residual"]) / r["closed_scale"] for r in rows)
    # Check 4: closed form with fitted gamma, error scaled by the oscillation envelope.
    c4 = max(r["closed_err_scaled"] for r in rows)
    checks = {"linear_vs_td1d_frozen_worst_rel": c1,
              "decomp_vs_linear_worst_abs": c2,
              "two_mode_vs_excess_worst_scaled": c3,
              "closed_vs_excess_worst_scaled": c4,
              "thresholds": {"c1": 5e-2, "c2": 1e-10, "c3": 1e-6, "c4": 2e-2},
              "passed": bool(c1 < 5e-2 and c2 < 1e-10 and c3 < 1e-6 and c4 < 2e-2)}
    (out / "summary.json").write_text(json.dumps(
        {"termination": "completed", "checks": checks, "rows": rows}, indent=1))
    print(json.dumps(checks, indent=1))
    for r in rows:
        print(f'{r["n"]:4d}{r["steps"]:6d} exc {r["linear_excess"]:+.4e} closed {r["closed_excess"]:+.4e} '
              f'err/scale {r["closed_err_scaled"]:.2e} 2mode_res {r["two_mode_residual"]:+.1e} '
              f'beta n^4 {r["beta_n4"]:.3f} Reg/fit {r["gamma_re"]/r["gamma_re_fit"]:.4f} '
              f'Img {r["gamma_im"]:+.3e}/{r["gamma_im_fit"]:+.3e} r1model {r["r1_model_excess"]:+.3e}')


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    out = pathlib.Path(__file__).parent / "runs" / "bloch_period" / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    main(out)
