#!/usr/bin/env python3
"""Return-mapping checks for the Taylor benchmark J2 update.

The update must land on the yield surface without overshoot and must book the
backward-Euler plastic work q_new * dgamma * V_p (not the trapezoidal
trial-stress average, which inflates W_p by the trial overshoot energy).
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from run_taylor_impact_benchmark import (TaylorState, constitutive,  # noqa: E402
                                         yield_stress, MATERIALS)

CFG = dict(material="copper", dx=0.2e-3)
DT = 1.0e-6
N = 4


def build(szz, srr=0.0, sth=0.0):
    """Zero strain rate, so only the return mapping acts on the stress."""
    x = np.column_stack((np.full(N, 2.0e-3), np.full(N, 4.0e-3)))
    sig = np.zeros((N, 2, 2))
    sig[:, 0, 0] = szz
    sig[:, 1, 1] = srr
    return TaylorState(x=x, v=np.zeros((N, 2)), C=np.zeros((N, 2, 2)),
                       G=np.zeros((N, 2, 2)), m=np.full(N, 1.0e-3),
                       V=np.full(N, 1.0e-9), sig=sig, sigt=np.full(N, sth),
                       ep=np.zeros(N), epdot=np.zeros(N),
                       wp=np.zeros(N), U=np.zeros(N), wp_trap=np.zeros(N))


def q_of(st):
    p = (st.sig[:, 0, 0] + st.sig[:, 1, 1] + st.sigt) / 3.0
    s = st.sig.copy()
    s[:, 0, 0] -= p
    s[:, 1, 1] -= p
    th = st.sigt - p
    snorm = np.sqrt(np.maximum(s[:, 0, 0] ** 2 + s[:, 1, 1] ** 2 + th ** 2
                               + 2.0 * s[:, 0, 1] ** 2, 0.0))
    return np.sqrt(1.5) * snorm


def check(szz, label):
    st = build(szz)
    w0 = st.wp.copy()
    q_tr = q_of(st)
    constitutive(st, CFG, DT)
    mat = MATERIALS["copper"]
    rf = np.ones(N)                       # rate factor 1 at the reference rate
    sig_y = yield_stress(mat, st.ep, rf)
    q_new = q_of(st)
    over = np.max(np.abs(q_new - sig_y) / sig_y)
    dg = st.ep.copy()
    wp_expected = q_new * dg * st.V
    wp_err = np.max(np.abs(st.wp - w0 - wp_expected)) / np.max(np.abs(wp_expected) + 1e-30)
    trapz = 0.5 * (q_tr + q_new) * dg * st.V
    print(f"{label}: q_tr={q_tr[0]/1e6:.3f} MPa  q_new={q_new[0]/1e6:.3f} MPa  "
          f"sig_y={sig_y[0]/1e6:.3f} MPa  dg={dg[0]:.4e}")
    print(f"   yield-surface overshoot = {over:.3e}, W_p rel err = {wp_err:.3e}, "
          f"trapezoid would inflate by {100*(np.sum(trapz-wp_expected)/np.sum(wp_expected)):.3f}%")
    assert over <= 1.0e-8, f"{label}: yield surface overshot by {over:.3e}"
    assert wp_err <= 1.0e-12, f"{label}: W_p is not q_new*dg*V_p (err {wp_err:.3e})"


def main():
    check(200.0e6, "first yield, ep<1e-5 (floor regime)")
    check(400.0e6, "well above yield")
    print("PASS: Newton return mapping and backward-Euler plastic work")


if __name__ == "__main__":
    main()
