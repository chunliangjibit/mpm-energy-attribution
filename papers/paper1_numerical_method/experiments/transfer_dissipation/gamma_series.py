"""Analytic expansion of the acoustic-pair cross coefficient gamma (bloch_period r2).

bloch_period.py measures gamma numerically and fits
  Re gamma = -(kh)^2/16,  Im gamma = omega dt/4 - (1-g)/(4 omega dt).
This script derives that fit from the reduced 2x2 acoustic model of one step and
checks the expansion against the full-matrix gamma on the r2 grid.

Reduced model. For the frozen USL APIC step the acoustic pair lives in the
two-dimensional grid-visible subspace. In the coordinates (v_grid, eps_grid) its
amplification is exactly (verified against the full 3ppc matrix below)

  M2 = [[ g,   -dt K ],
        [ dt g, 1 - dt^2 K ]]

with g the dt = 0 velocity gain, K = sum m |c_e|^2 / m_g the strain stiffness of the
stencil, and the physical energy E = (p |a|^2 + K |e|^2)/4 where p = sum m |c_v|^2 / m_g
and c_v, c_e are the grid-to-particle stencil sums. The initial state v = sin(2 pi X),
C = dv/dx, eps = 0 maps to the point (Y, dt Y) after one step, with |Y|^2 the
velocity-transfer factor of that state.

With lambda_+ lambda_- = g and lambda_+ + lambda_- = g + 1 - dt^2 K, the cross
coefficient is exactly (sympy, diff 0 against the eigenvector formula)

  gamma = |Y|^2 (1 - lambda_-) ( p (1 - lambda_-)/lambda_-^2 + (1 - lambda_+) )
          / (lambda_+ - lambda_-)^2.

Expansion. Write lambda_+- = sqrt(1 - eps) e^(+- i theta), eps = 1 - g, and
p = 1 - eps - q. Then q = g - p is the part of the transfer loss that the K + U
metric does not see. Expanding in q, eps and theta (sympy series, orders recorded
in the run config) gives, with y = |Y|^2 - 1,

  Re gamma = (1 + y) [ -q/4 - theta^2/8 + eps/4 - eps^2/(8 theta^2) - 5 q eps/8 ] + ...
  Im gamma = (1 + y) [ theta/4 - eps/(4 theta) - q theta/4 + 5 eps theta/24
                       + q eps/(4 theta) - 5 eps^2/(16 theta) ] + ...

The omitted terms are O(theta^3, q theta^2, eps theta, q^2, eps^2 theta, eps^3/theta^3).

Stencil sums (quadratic B-spline, D = h^2/4, h = 1). For a particle at fractional
position t the moments of the stencil are sum w = 1, sum w d = 0, sum w d^2 = 1/4,
so the relative grid-to-particle sums expand as

  |c_v|^2 = 1 - kappa^2/4 + O(kappa^4),
  |c_e|^2 = kappa^2 + O(kappa^4),
  Y_p     = 1 + kappa^2/8 + O(kappa^3),

with coefficients independent of t through this order. With |Y|^2 = |mean_p Y_p|^2 this gives q = (kh)^2/4 + O((kh)^4) and y = (kh)^2/4 + O((kh)^4), so the leading
terms of the expansion are exactly the fit above, since theta = omega dt (1 + O((kh)^2)).
The t dependence, and therefore the particle offset, enters only at O((kh)^4).
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import pathlib

import numpy as np

import bloch
import bloch_period as bp

KW = bp.KW


def stencil_sums(kappa, offset, ppc=2, basis="quad"):
    """p = mean |c_v|^2, K = mean |c_e|^2 and |Y|^2 = |mean Y_p|^2 over the ppc particles."""
    xs = (np.arange(ppc) + offset) / ppc
    sts = [bloch.stencil(x, basis) for x in xs]
    cv = np.array([np.sum(w * np.exp(1j * kappa * nd)) for nd, w, dw, d, _ in sts])
    ce = np.array([np.sum(dw * np.exp(1j * kappa * nd)) for nd, w, dw, d, _ in sts])
    Y = np.array([np.sum(w * np.exp(-1j * kappa * d) * (1 + 1j * kappa * d))
                  for nd, w, dw, d, _ in sts])
    # |Y|^2 is the squared modulus of the particle-averaged transfer factor, not the mean of |Y_p|^2.
    return float(np.mean(np.abs(cv) ** 2)), float(np.mean(np.abs(ce) ** 2)), float(abs(np.mean(Y)) ** 2)


def reduced_gamma(g, dt, K, p, Y2):
    """Exact gamma of the reduced 2x2 model (oscillatory branch)."""
    lam = np.linalg.eigvals(np.array([[g, -dt * K], [dt * g, 1 - dt * dt * K]], float))
    lp = lam[np.argmax(lam.imag)]
    lm = np.conj(lp)
    return Y2 * (1 - lm) * (p * (1 - lm) / lm ** 2 + (1 - lp)) / (lp - lm) ** 2, lp


def series_gamma(q, eps, theta, y):
    """Expansion of gamma through the orders stated in the module docstring."""
    re = -q / 4 - theta ** 2 / 8 + eps / 4 - eps ** 2 / (8 * theta ** 2) - 5 * q * eps / 8
    im = (theta / 4 - eps / (4 * theta) - q * theta / 4 + 5 * eps * theta / 24
          + q * eps / (4 * theta) - 5 * eps ** 2 / (16 * theta))
    return (1 + y) * complex(re, im)


def main(out):
    cfg = {"case": KW, "ns": [32, 64, 128], "Ns": [256, 512, 1024, 2048, 4096, 8192],
           "offsets_for_stencil_check": [0.1, 0.25, 0.381, 0.5],
           "source": "runs/bloch_period/r2",
           "series": "Re = (1+y)[-q/4 - theta^2/8 + eps/4 - eps^2/(8 theta^2) - 5 q eps/8], "
                     "Im = (1+y)[theta/4 - eps/(4 theta) - q theta/4 + 5 eps theta/24 "
                     "+ q eps/(4 theta) - 5 eps^2/(16 theta)]",
           "error_scale": "(kh)^2/16 + omega dt/4 + (1-g)/(4 omega dt)"}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    ref = {(r["n"], r["steps"]): r for r in
           json.loads((pathlib.Path(__file__).parent / "runs" / "bloch_period" / "r2"
                       / "summary.json").read_text())["rows"]}
    rows = []
    for n in cfg["ns"]:
        kh = 2 * np.pi / n
        g = bloch.zero_dt_gain(kh, **KW)
        p, K, Y2 = stencil_sums(kh, KW["offset"])
        for N in cfg["Ns"]:
            dt = n / N
            wdt = bp.OMEGA / N
            gr, lp = reduced_gamma(g, dt, K, p, Y2)
            ge = complex(ref[(n, N)]["gamma_re"], ref[(n, N)]["gamma_im"])
            theta = float(np.angle(lp))
            gs = series_gamma(g - p, 1.0 - g, theta, Y2 - 1.0)
            gf = complex(ref[(n, N)]["gamma_re_fit"], ref[(n, N)]["gamma_im_fit"])
            scale = kh * kh / 16 + wdt / 4 + (1.0 - g) / (4 * wdt)
            rows.append(dict(n=n, steps=N, Cr=dt, one_minus_g=1.0 - g,
                             p=p, K=K, Y2=Y2, q=g - p, theta=theta, theta_over_omega_dt=theta / wdt,
                             gamma_full_re=ge.real, gamma_full_im=ge.imag,
                             gamma_reduced_re=gr.real, gamma_reduced_im=gr.imag,
                             reduced_rel_err=abs(gr - ge) / abs(ge),
                             gamma_series_re=gs.real, gamma_series_im=gs.imag,
                             series_err_scaled=abs(gs - ge) / scale,
                             fit_err_scaled=abs(gf - ge) / scale))
    # Stencil expansion: q and y approach (kh)^2/4 from below, independent of offset.
    stencil_rows = []
    for off in cfg["offsets_for_stencil_check"]:
        for n in cfg["ns"]:
            kh = 2 * np.pi / n
            g = bloch.zero_dt_gain(kh, ppc=2, offset=off, basis="quad", scheme="apic")
            p, K, Y2 = stencil_sums(kh, off)
            stencil_rows.append(dict(offset=off, n=n,
                                     q_over_kh2_4=(g - p) / (kh * kh / 4),
                                     y_over_kh2_4=(Y2 - 1.0) / (kh * kh / 4),
                                     K_over_kh2=K / kh ** 2,
                                     one_minus_g_over_kh4=(1.0 - g) / kh ** 4))
    c_red = max(r["reduced_rel_err"] for r in rows)
    c_series = max(r["series_err_scaled"] for r in rows)
    # Relative O((kh)^2) correction coefficient: (ratio - 1)/(kh)^2. Bounded => leading terms exact.
    c_stencil = max(max(abs(r["q_over_kh2_4"] - 1.0), abs(r["y_over_kh2_4"] - 1.0),
                        abs(r["K_over_kh2"] - 1.0)) / (2 * np.pi / r["n"]) ** 2 for r in stencil_rows)
    checks = {"reduced_vs_full_worst_rel": c_red,
              "series_vs_full_worst_scaled": c_series,
              "stencil_rel_kh2_coeff_worst": c_stencil,
              "thresholds": {"reduced": 1e-8, "series": 2e-4, "stencil": 1.0},
              "passed": bool(c_red < 1e-8 and c_series < 2e-4 and c_stencil < 1.0)}
    (out / "summary.json").write_text(json.dumps(
        {"termination": "completed", "checks": checks, "rows": rows,
         "stencil_rows": stencil_rows}, indent=1))
    print(json.dumps(checks, indent=1))
    for r in rows:
        print(f'{r["n"]:4d}{r["steps"]:6d} th/wdt {r["theta_over_omega_dt"]:.6f} '
              f'red {r["reduced_rel_err"]:.1e} series/scale {r["series_err_scaled"]:.2e} '
              f'fit/scale {r["fit_err_scaled"]:.2e}')


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    out = pathlib.Path(__file__).parent / "runs" / "gamma_series" / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    main(out)
