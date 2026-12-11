#!/usr/bin/env python3
"""Rigid-rotation unit test for the Jaumann corotational update.

Axis convention of the solver: component 0 = z, component 1 = r, and
G[a, b] = d v_a / d x_b.  A body rotating with rate theta_dot about the axis
normal to the (z, r) plane has

    v_z = -theta_dot * r,      v_r = +theta_dot * z,

so G[1, 0] - G[0, 1] = 2 theta_dot and the forward rotation angle of one step
is w = 0.5 * (G[1, 0] - G[0, 1]) * dt.  The stress update must reproduce

    sigma_new = R sigma R^T,   R = [[cos w, -sin w], [sin w, cos w]],

exactly, because a pure rotation produces no strain and therefore no elastic
increment.  A flipped sign maps sigma_zr to -sigma_zr, which this test catches.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from run_taylor_impact_benchmark import TaylorState, constitutive  # noqa: E402

CFG = dict(material="copper", dx=0.2e-3)
DT = 1.0e-6
THETA_DOT = 3.0e5          # rad/s; w = 0.3 rad over the step
S0 = 1.0e6                 # well below the 65 MPa yield stress: elastic


def build(rate, n=5):
    """Particles on a ring, v_r = 0 so the hoop strain term vanishes."""
    z = np.linspace(1.0e-3, 5.0e-3, n)
    r = np.full(n, 4.0e-3)
    x = np.column_stack((z, r))
    v = np.column_stack((-rate * r, np.zeros(n)))   # pure rotation, v_r = 0
    G = np.zeros((n, 2, 2))
    # Bilinear field consistent with v_z = -rate*r, v_r = +rate*z
    G[:, 0, 1] = -rate
    G[:, 1, 0] = +rate
    sig = np.zeros((n, 2, 2))
    sig[:, 0, 0] = S0
    return TaylorState(x=x, v=v, C=np.zeros((n, 2, 2)), G=G,
                       m=np.full(n, 1.0e-3), V=np.full(n, 1.0e-9),
                       sig=sig, sigt=np.zeros(n), ep=np.zeros(n),
                       epdot=np.zeros(n), wp=np.zeros(n), U=np.zeros(n),
                       wp_trap=np.zeros(n))


def expected(sig, w):
    R = np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]])
    return R @ sig @ R.T


def main():
    st = build(THETA_DOT)
    sig0 = st.sig[0].copy()
    constitutive(st, CFG, DT)
    w = 0.5 * (st.G[0, 1, 0] - st.G[0, 0, 1]) * DT      # analytic forward angle
    want = expected(sig0, w)
    got = st.sig[0]
    err = np.max(np.abs(got - want)) / np.max(np.abs(want))

    # Sign-specific check: with sigma_zz = S0 and a positive rotation,
    # sigma_zr must be positive and of order S0 * w.
    sign_ok = got[0, 1] > 0.0
    mag_ok = abs(got[0, 1] - S0 * np.sin(w) * np.cos(w)) / S0 < 1.0e-8
    trace_ok = abs(got[0, 0] + got[1, 1] - S0) / S0 < 1.0e-12

    print(f"w = {w:.6f} rad")
    print("sigma_new =\n", got)
    print("expected  =\n", want)
    print(f"max relative error = {err:.3e}")
    print(f"sign(sigma_zr) ok = {sign_ok}   magnitude ok = {mag_ok}   "
          f"trace ok = {trace_ok}")
    assert err < 1.0e-10, f"Jaumann update does not reproduce R sigma R^T (err={err:.3e})"
    assert sign_ok, "sigma_zr has the wrong sign: spin tensor is reversed"
    assert mag_ok, "sigma_zr magnitude is wrong"
    assert trace_ok, "trace not preserved under rotation"
    print("PASS: Jaumann corotational update is correct")


if __name__ == "__main__":
    main()
