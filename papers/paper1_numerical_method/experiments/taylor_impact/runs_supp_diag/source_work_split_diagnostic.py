#!/usr/bin/env python3
"""Standalone axisymmetric MPM Taylor-impact benchmark with J2 elastoplasticity.

Geometry
    Cylinder of length L0 and radius R0, axis r = 0, rigid frictionless wall at
    z = 0.  All particles start with axial velocity -V0 and touch the wall.

Discretisation
    Quadratic B-spline USL-MPM, mirror image across the axis, hoop stress term
    and axis projection.  Two transfer variants are available: APIC (affine
    particle-in-cell, default) and standard PIC (C_p = 0).  Two wall treatments
    are available: a particle-level conservative penalty (default) and a nodal
    normal-velocity projection.  Both wall losses are booked explicitly.

Constitutive model
    Rate-independent J2 plastic flow with Jaumann corotation and isotropic
    Johnson-Cook hardening
        sigma_y(ep, epdot) = (A + B ep^n) (1 + C ln(epdot/epdot0)),
    with the plastic strain rate taken from the previous step of the return
    mapping and floored at the reference rate.  The copper constants are the
    OFHC-copper Johnson-Cook set used for the classical 25.4 mm x 7.6 mm
    Taylor benchmark (Sulsky 1996; Zhou 2024 Table 5).  The steel set is the
    project 30CrMnSiNi2A configuration with C = 0.

Energy accounting (per step)
    Delta(K_p + K_a) = W_g - L_s - L_f - L_axis - L_wall
    Delta(K_p + U)   = -L_s - L_f - L_axis - L_wall - Delta K_a - W_p + R_WU
    U = elastic strain energy + penalty-wall potential
    R_WU = W_g + Delta U + Delta W_p

Outputs
    config.json, summary.json, history.csv, fields_final.npz, profile_final.csv
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import csv
import json
import pathlib
import resource
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent

MATERIALS = {
    "copper": dict(rho=8940.0, E=115.0e9, nu=0.31, A=65.0e6, B=356.0e6, n=0.37, C=0.013,
                   epsdot0=1.0,
                   label="OFHC copper, Johnson-Cook constants of the Taylor benchmark "
                         "(Sulsky 1996; Zhou 2024 Table 5)"),
    "copper_c0": dict(rho=8940.0, E=115.0e9, nu=0.31, A=65.0e6, B=356.0e6, n=0.37, C=0.0,
                   epsdot0=1.0, label="copper, rate term removed (diagnostic)"),
    "steel": dict(rho=7790.0, E=200.4e9, nu=0.3, A=1269.0e6, B=810.18e6, n=0.479, C=0.0,
                  epsdot0=1.0,
                  label="30CrMnSiNi2A project configuration, rate independent (C = 0)"),
}

# Johnson-Holmquist (1988) experimental feature sizes for the OFHC copper bar.
EXPERIMENT = dict(length=16.2e-3, diameter=13.5e-3, bulge=10.1e-3)
BULGE_STATION = 0.2  # measured 0.2 L0 above the impact surface


def lame(mat):
    E, nu = mat["E"], mat["nu"]
    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    kb = lam + 2.0 * mu / 3.0
    return lam, mu, kb


def w_quad(t):
    return np.stack([0.5 * (1.5 - t) ** 2, 0.75 - (t - 1.0) ** 2,
                     0.5 * (t - 0.5) ** 2], axis=-1)


def dw_quad(t, dx):
    return np.stack([t - 1.5, -2.0 * (t - 1.0), t - 0.5], axis=-1) / dx


class TaylorState:
    __slots__ = ("x", "v", "C", "G", "m", "V", "sig", "sigt", "ep", "epdot", "wp", "U",
                 "wp_trap")

    def __init__(self, **kw):
        for k, val in kw.items():
            setattr(self, k, val)


def build_state(cfg):
    """Particle lattice that covers the exact cylinder at any grid spacing."""
    mat = MATERIALS[cfg["material"]]
    rho = mat["rho"]
    h, R, L = cfg["dx"], cfg["radius"], cfg["length"]
    nzc = max(1, int(round(L / h)))
    nrc = max(1, int(round(R / h)))
    hz, hr = L / nzc, R / nrc
    pts = [((iz + oz) * hz, (ir + orr) * hr)
           for iz in range(nzc) for ir in range(nrc)
           for oz in (0.25, 0.75) for orr in (0.25, 0.75)]
    x = np.asarray(pts, dtype=np.float64)
    r = x[:, 1]
    V = 2.0 * np.pi * r * (hz / 2.0) * (hr / 2.0)
    m = rho * V
    n = len(m)
    v = np.zeros((n, 2))
    v[:, 0] = -cfg["V0"]
    st = TaylorState(x=x, v=v, C=np.zeros((n, 2, 2)), G=np.zeros((n, 2, 2)), m=m, V=V,
                     sig=np.zeros((n, 2, 2)), sigt=np.zeros(n),
                     ep=np.zeros(n), epdot=np.zeros(n), wp=np.zeros(n), U=np.zeros(n),
                     wp_trap=np.zeros(n))
    return st


def mat_E(st, cfg):
    return MATERIALS[cfg["material"]]["E"]


def rate_factor(mat, epdot):
    C = mat.get("C", 0.0)
    if C <= 0.0:
        return np.ones_like(epdot)
    return 1.0 + C * np.log(np.maximum(epdot, mat["epsdot0"]) / mat["epsdot0"])


def yield_stress(mat, ep, rf):
    return (mat["A"] + mat["B"] * np.maximum(ep, 1.0e-5) ** mat["n"]) * rf


def hardening_modulus(mat, ep, rf):
    """Derivative of the floored Johnson-Cook yield stress, bounded at zero strain."""
    return np.where(ep > 1.0e-5,
                    mat["B"] * mat["n"] * np.maximum(ep, 1.0e-5) ** (mat["n"] - 1.0) * rf,
                    0.0)


def constitutive(st, cfg, dt):
    """Jaumann-rate J2 radial return driven by the gathered affine velocity gradient."""
    mat = MATERIALS[cfg["material"]]
    lam, mu, kb = lame(mat)
    G, v = st.G, st.v
    n = len(v)
    r_q = np.maximum(st.x[:, 1], 0.25 * cfg["dx"])
    etr = G[:, 0, 0] + G[:, 1, 1] + v[:, 1] / r_q
    dep = np.empty((n, 2, 2))
    dep[:, 0, 0] = G[:, 0, 0]
    dep[:, 1, 1] = G[:, 1, 1]
    dep[:, 0, 1] = dep[:, 1, 0] = 0.5 * (G[:, 0, 1] + G[:, 1, 0])

    # Axis convention component 0 = z, component 1 = r, with G[a, b] = dv_a/dx_b.
    # For v_z = -w_dot r, v_r = +w_dot z the forward rotation angle of the step is
    # w = 0.5 (G[1,0] - G[0,1]) dt, and sigma <- R sigma R^T with
    # R = [[cos w, -sin w], [sin w, cos w]].
    w = 0.5 * (G[:, 1, 0] - G[:, 0, 1]) * dt
    cw, sw = np.cos(w), np.sin(w)
    R = np.zeros((n, 2, 2))
    R[:, 0, 0], R[:, 0, 1] = cw, -sw
    R[:, 1, 0], R[:, 1, 1] = sw, cw
    sig = np.einsum("pab,pbc,pdc->pad", R, st.sig, R)
    sigt = st.sigt.copy()

    dvol = lam * etr * dt
    sig[:, 0, 0] += dvol + 2.0 * mu * dep[:, 0, 0] * dt
    sig[:, 1, 1] += dvol + 2.0 * mu * dep[:, 1, 1] * dt
    sig[:, 0, 1] += 2.0 * mu * dep[:, 0, 1] * dt
    sig[:, 1, 0] += 2.0 * mu * dep[:, 1, 0] * dt
    sigt += dvol + 2.0 * mu * (v[:, 1] / r_q) * dt

    p = (sig[:, 0, 0] + sig[:, 1, 1] + sigt) / 3.0
    s = sig.copy()
    s[:, 0, 0] -= p
    s[:, 1, 1] -= p
    sth = sigt - p
    snorm = np.sqrt(np.maximum(s[:, 0, 0] ** 2 + s[:, 1, 1] ** 2 + sth ** 2
                               + 2.0 * s[:, 0, 1] ** 2, 0.0))
    q_tr = np.sqrt(1.5) * snorm
    rf = rate_factor(mat, st.epdot)
    f = q_tr - yield_stress(mat, st.ep, rf)
    active = f > 0.0
    idx = np.flatnonzero(active)
    dg = np.zeros(n)
    if idx.size:
        # Newton solution of g(dg) = q_tr - 3 mu dg - sigma_y(ep + dg) = 0,
        # safeguarded by the bracket [0, q_tr / 3 mu] in which g changes sign.
        # The floored hardening modulus keeps the slope bounded at zero strain.
        ep0, q_tr_a, rf_a = st.ep[idx], q_tr[idx], rf[idx]
        lo = np.zeros_like(ep0)
        hi = q_tr_a / (3.0 * mu)
        g = np.zeros_like(ep0)
        for _ in range(12):
            sig_y = yield_stress(mat, ep0 + g, rf_a)
            res = q_tr_a - 3.0 * mu * g - sig_y
            if np.all(np.abs(res) <= 1.0e-10 * sig_y):
                break
            lo = np.where(res > 0.0, g, lo)
            hi = np.where(res <= 0.0, g, hi)
            H = hardening_modulus(mat, ep0 + g, rf_a)
            step = g + res / (3.0 * mu + H)
            g = np.where((step > lo) & (step < hi), step, 0.5 * (lo + hi))
        dg[idx] = g
        fac = 1.0 - 3.0 * mu * g / np.maximum(q_tr_a, 1.0e-30)
        s[idx] *= fac[:, None, None]
        sth[idx] *= fac
        st.ep[idx] += g
    q_new = q_tr - 3.0 * mu * dg
    # Physical plastic work of the backward-Euler increment, q_new * dg * V_p.
    st.wp += q_new * dg * st.V
    # Diagnostic only: trapezoidal (released elastic energy) plastic work,
    # 0.5 (q_tr + q_new) dg V_p, differing from the ledger entry by 1.5 mu dg^2 V_p.
    st.wp_trap += 0.5 * (q_tr + q_new) * dg * st.V
    # Explicit rate estimate carried to the next step; inactive particles keep
    # a decaying memory of their last plastic rate.
    st.epdot = np.where(active, dg / dt, 0.9 * st.epdot)

    # Elastic strain energy from the deviatoric stress and pressure, before
    # the hydrostatic part is added back into the stored stress.
    st.U = ((s[:, 0, 0] ** 2 + s[:, 1, 1] ** 2 + sth ** 2 + 2.0 * s[:, 0, 1] ** 2)
            / (4.0 * mu) + p ** 2 / (2.0 * kb)) * st.V
    sig = s
    sig[:, 0, 0] += p
    sig[:, 1, 1] += p
    st.sig = sig
    st.sigt = sth + p
    st.V = st.V * np.maximum(1.0 + etr * dt, 0.25)


def p2g(st, cfg, dt):
    h = cfg["dx"]
    nx, ny = cfg["nx"], cfg["ny"]
    x = st.x
    # Axial node index i corresponds to z = (i - 1) h, so node rows 0 and 1
    # (z = -h and z = 0) form the rigid wall and particles at z >= h/4 keep a
    # full three-node support.
    xg = x.copy()
    xg[:, 0] += h
    base = np.floor(xg / h - 0.5).astype(np.int64)
    fx = xg / h - base
    wx, wy = w_quad(fx[:, 0]), w_quad(fx[:, 1])
    dwx, dwy = dw_quad(fx[:, 0], h), dw_quad(fx[:, 1], h)
    ii, jj = np.meshgrid(np.arange(3), np.arange(3), indexing="ij")
    ii, jj = ii.ravel(), jj.ravel()
    W = wx[:, ii] * wy[:, jj]
    node_i = base[:, 0:1] + ii[None, :]
    node_j_raw = base[:, 1:2] + jj[None, :]
    mirror = node_j_raw < 0
    node_j = np.abs(node_j_raw)
    valid = (node_i >= 0) & (node_i < nx) & (node_j < ny)
    node_i_s = np.where(valid, node_i, 0)
    node_j_s = np.where(valid, node_j, 0)
    W = np.where(valid, W, 0.0)
    # Affine offsets use the raw (pre-mirror) node coordinate; the radial
    # component of every vector is flipped separately on mirrored nodes.
    dpos = (np.stack((node_i, node_j_raw), axis=2) - xg[:, None, :] / h) * h
    dpos = np.where(valid[:, :, None], dpos, 0.0)
    dpos = np.stack((np.where(valid, dpos[:, :, 0], 0.0),
                     np.where(valid, dpos[:, :, 1], 0.0)), axis=2)
    if cfg.get("scheme", "apic") in ("pic", "flip"):
        pred = np.broadcast_to(st.v[:, None, :], (len(st.v), 9, 2)).copy()
    else:
        pred = st.v[:, None, :] + np.einsum("pab,pnb->pna", st.C, dpos)
    grads = np.stack((dwx[:, ii] * wy[:, jj], wx[:, ii] * dwy[:, jj]), axis=2)
    r_q = np.maximum(x[:, 1], 0.25 * h)
    hoop = np.zeros_like(grads)
    hoop[:, :, 1] = -dt * (st.V / r_q)[:, None] * st.sigt[:, None] * W
    impulse = -dt * st.V[:, None, None] * np.einsum("pab,pnb->pna", st.sig, grads) + hoop
    wall_mode = cfg.get("wall", "penalty")
    if wall_mode == "penalty":
        # Particle-level penalty wall at z = 0.  The contact potential is
        # stored and added to the physical energy, so the wall is conservative.
        k_wall = cfg.get("k_wall", 10.0 * mat_E(st, cfg) / h ** 2)
        pen = np.maximum(-x[:, 0], 0.0)
        f_pen = k_wall * pen * st.V
        impulse[:, :, 0] += W * dt * f_pen[:, None]
        U_wall = float(np.sum(0.5 * k_wall * pen ** 2 * st.V))
    else:
        U_wall = 0.0
    flip = np.array([1.0, -1.0])
    pred = np.where(mirror[:, :, None], pred * flip, pred)
    impulse = np.where(mirror[:, :, None], impulse * flip, impulse)
    impulse = np.where(valid[:, :, None], impulse, 0.0)

    flat = (node_i_s * ny + node_j_s).ravel()
    size = nx * ny
    mass = np.bincount(flat, weights=(W * st.m[:, None]).ravel(), minlength=size)
    mom = np.stack([np.bincount(flat, weights=(W[:, :, None] * st.m[:, None, None] * pred)[:, :, a].ravel(),
                                minlength=size) for a in range(2)], axis=1)
    force = np.stack([np.bincount(flat, weights=impulse[:, :, a].ravel(), minlength=size)
                      for a in range(2)], axis=1)
    return mass, mom, force, (flat, W, dpos, mirror, pred, valid, grads, U_wall)


def step(st, cfg, dt):
    h = cfg["dx"]
    nx, ny = cfg["nx"], cfg["ny"]
    mass, mom, force, (flat, W, dpos, mirror, pred, valid, grads, U_wall) = p2g(st, cfg, dt)
    mass2, mom2, force2 = mass.reshape(nx, ny), mom.reshape(nx, ny, 2), force.reshape(nx, ny, 2)
    # Symmetry axis: the essential boundary condition delta v_r|_{r=0} = 0 means
    # the axis column carries no radial degree of freedom, so it can produce no
    # radial internal virtual work.  Zero the radial nodal force on that column
    # before the force work and the pre-projection acceleration are formed; the
    # radial velocity scattered onto it is then removed by the projection below
    # and booked only in L_axis.  This leaves every particle trajectory, the
    # feature sizes and the nonnegative transfer terms bitwise unchanged.
    force2[:, 0, 1] = 0.0
    occ = mass2 > 0
    y = np.zeros_like(mom2)
    y[occ] = mom2[occ] / mass2[occ][:, None]
    a_pre = y.copy()
    a_pre[occ] += force2[occ] / mass2[occ][:, None]
    Wg = float(np.sum((0.5 * (y + a_pre) * force2).sum(2), where=occ))
    a = a_pre.copy()
    # Symmetry-axis projection: the radial node velocity at r = 0 is set to
    # zero.  The removed energy is the radial kinetic energy of that column.
    L_axis = 0.5 * float(np.sum(mass2[:, 0] * a_pre[:, 0, 1] ** 2))
    a[:, 0, 1] = 0.0
    # Wall-adjacent nodal projection (used only in the projection-wall variant):
    # rows 0 and 1 carry z = -h and z = 0.  One-sided Signorini projection of
    # the axial node velocity; the removed normal kinetic energy is L_wall.
    L_wall = 0.0
    if cfg.get("wall", "penalty") == "projection":
        vin = np.minimum(a_pre[0:2, :, 0], 0.0)
        L_wall = 0.5 * float(np.sum(mass2[0:2] * vin ** 2))
        a[0:2, :, 0] = np.maximum(a_pre[0:2, :, 0], 0.0)
    af, yf = a.reshape(-1, 2), y.reshape(-1, 2)
    npart = len(st.m)
    a_g = af[flat].reshape(npart, 9, 2)
    y_g = yf[flat].reshape(npart, 9, 2)
    flip = np.array([1.0, -1.0])
    a_g = np.where(mirror[:, :, None], a_g * flip, a_g)
    # y lives in the half-plane node frame, so it is compared to the flipped
    # prediction without an additional flip (td_axisym convention).
    scheme = cfg.get("scheme", "apic")
    v_new = np.sum(W[:, :, None] * a_g, axis=1)
    dK_tr = 0.0
    if scheme == "flip":
        # FLIP / FLIP--PIC (default beta = 1, pure FLIP).  The particle velocity
        # is advanced by the increment of the grid velocity, not replaced by the
        # affine projection, so the gather stage has no nonnegative
        # least-squares residual.  Its energy difference is signed and is booked
        # as such; the affine state is not used and is reset to zero.
        y_gp = np.where(mirror[:, :, None], y_g * flip, y_g)
        inc = np.sum(W[:, :, None] * (a_g - y_gp), axis=1)
        beta = float(cfg.get("flip_beta", 1.0))
        v_pic = np.sum(W[:, :, None] * a_g, axis=1)
        v_new = (1.0 - beta) * v_pic + beta * (st.v + inc)
        C_new = np.zeros_like(st.C)
        resid = a_g - v_new[:, None, :]
    elif scheme == "pic":
        C_new = np.zeros_like(st.C)
        resid = a_g - v_new[:, None, :]
    else:
        B = np.einsum("pn,pna,pnb->pab", W, a_g, dpos)
        D = h * h / 4.0
        C_new = B / D
        resid = a_g - v_new[:, None, :] - np.einsum("pab,pnb->pna", C_new, dpos)
    L_s = 0.5 * float(np.sum(st.m[:, None] * W * np.sum((pred - y_g) ** 2, axis=2)))
    if scheme == "flip":
        # Signed gather-stage difference K_g^+ - (K_p^+ + K_a^+); negative when
        # the FLIP increment adds kinetic energy to the particles.
        K_g_new = 0.5 * float(np.sum(mass2[occ] * np.sum(a[occ] ** 2, axis=1)))
        K_p_new = 0.5 * float(np.sum(st.m * np.sum(v_new ** 2, axis=1)))
        K_p_old = 0.5 * float(np.sum(st.m * np.sum(st.v ** 2, axis=1)))
        K_a_new = 0.5 * (h * h / 4.0) * float(np.sum(st.m[:, None, None] * C_new ** 2))
        L_f = K_g_new - (K_p_new + K_a_new)
        dK_tr = (K_p_new - K_p_old) - Wg + L_axis + L_wall
    else:
        L_f = 0.5 * float(np.sum(st.m[:, None] * W * np.sum(resid ** 2, axis=2)))
    st.G = np.einsum("pna,pnb->pab", a_g, grads)
    st.x = st.x + dt * v_new
    st.v = v_new
    st.C = C_new
    P = float(np.sum((force2 * a).sum(2), where=occ))
    Wg_rows = float(np.sum((0.5 * (y + a_pre) * force2).sum(2)[0:2], where=occ[0:2]))
    P_rows = float(np.sum((force2 * a).sum(2)[0:2], where=occ[0:2]))
    mbar = float(np.mean(st.m))
    lowm = occ & (mass2 < 0.05 * mbar)
    A_low = float(np.sum(((0.5 * (y + a_pre) - a) * force2).sum(2), where=lowm))
    return dict(Wg=Wg, L_s=L_s, L_f=L_f, L_axis=L_axis, L_wall=L_wall, U_wall=U_wall,
                dK_tr=dK_tr, P=P, Wg_rows=Wg_rows, P_rows=P_rows, A_low=A_low)


def wall_potential(st, cfg):
    """Stored energy of the particle-level penalty wall at the current positions."""
    if cfg.get("wall", "penalty") != "penalty":
        return 0.0
    h = cfg["dx"]
    k_wall = cfg.get("k_wall", 10.0 * mat_E(st, cfg) / h ** 2)
    pen = np.maximum(-st.x[:, 0], 0.0)
    return float(np.sum(0.5 * k_wall * pen ** 2 * st.V))


def kinetic(st):
    return 0.5 * float(np.sum(st.m * np.sum(st.v ** 2, axis=1)))


def kinetic_affine(st, h):
    return 0.5 * (h * h / 4.0) * float(np.sum(st.m[:, None, None] * st.C ** 2))


def feature_sizes(st, cfg):
    """Length, impact-face diameter and bulge of the deformed bar."""
    z, rr = st.x[:, 0], st.x[:, 1]
    length = float(z.max() - z.min())
    near = z < 1.0e-3
    diameter = 2.0 * float(rr[near].max()) if np.any(near) else 2.0 * float(rr.max())
    edges = np.linspace(0.0, float(z.max()), 241)
    idx = np.clip(np.searchsorted(edges, z), 0, len(edges) - 2)
    prof = np.zeros(len(edges) - 1)
    np.maximum.at(prof, idx, rr)
    occ = prof > 0.0
    zc = 0.5 * (edges[1:] + edges[:-1])
    bulge = 2.0 * float(np.interp(BULGE_STATION * cfg["length"], zc[occ], prof[occ]))
    return length, diameter, bulge


def peak_rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


DIAG = {}
def run(cfg, outdir, smoke=False):
    outdir = pathlib.Path(outdir)
    if outdir.exists():
        raise SystemExit(f"refusing to overwrite {outdir}")
    outdir.mkdir(parents=True)
    mat = MATERIALS[cfg["material"]]
    lam, mu, kb = lame(mat)
    cp = np.sqrt((lam + 2.0 * mu) / mat["rho"])
    h = cfg["dx"]
    cfg["nx"] = int(np.ceil(cfg["length"] * (1.0 + cfg["tail"]) / h)) + 3
    cfg["ny"] = int(np.ceil(cfg["radius"] * cfg["rdomain"] / h)) + 1
    dt = cfg["cfl"] * h / cp
    nsteps = int(round(cfg["t_end"] / dt))
    if smoke:
        nsteps = min(nsteps, 400)
    st = build_state(cfg)
    hist = []
    cum = dict(Ls=0.0, Lf=0.0, Laxis=0.0, Lwall=0.0)
    cum_dK_tr = 0.0
    worst = 0.0
    worst_loaded = 0.0
    t0 = time.time()
    vmax = float(np.max(np.abs(st.v)))
    K0_init = kinetic(st)
    Uw_old = wall_potential(st, cfg)
    for n in range(nsteps):
        K0 = kinetic(st)
        Ka0 = kinetic_affine(st, h)
        acc = step(st, cfg, dt)
        U_old = float(np.sum(st.U)); Uw_prev = Uw_old
        Wp_old = float(np.sum(st.wp))
        constitutive(st, cfg, dt)
        Uw_new = wall_potential(st, cfg)
        dU = float(np.sum(st.U)) - U_old + Uw_new - Uw_old
        Uw_old = Uw_new
        dWp = float(np.sum(st.wp)) - Wp_old
        K1, Ka1 = kinetic(st), kinetic_affine(st, h)
        lhs = (K1 + Ka1) - (K0 + Ka0)
        rhs = (acc["Wg"] - acc["L_s"] - acc["L_f"] - acc["L_axis"]
               - acc["L_wall"])
        scale = max(abs(lhs), abs(acc["Wg"]), acc["L_s"], abs(acc["L_f"]), 1.0e-16)
        res = abs(lhs - rhs) / scale
        worst = max(worst, res)
        if max(abs(acc["Wg"]), acc["L_s"], abs(acc["L_f"])) > 1.0e-6 * K0_init:
            worst_loaded = max(worst_loaded, res)
        for k, key in (("Ls", "L_s"), ("Lf", "L_f"), ("Laxis", "L_axis"), ("Lwall", "L_wall")):
            cum[k] += acc[key]
        cum_dK_tr += acc.get("dK_tr", 0.0)
        R_WU = acc["Wg"] + dU + dWp
        for k_, v_ in (("A", acc["Wg"] - acc["P"]), ("B", acc["P"] + dU + dWp),
                       ("Arows", acc["Wg_rows"] - acc["P_rows"]), ("Alow", acc["A_low"]),
                       ("dUw", Uw_new - Uw_prev), ("R", R_WU)):
            DIAG[k_] = DIAG.get(k_, 0.0) + v_
        U_tot = float(np.sum(st.U)) + Uw_new
        vmax = max(vmax, float(np.max(np.abs(st.v))))
        if n % 25 == 0 or n == nsteps - 1:
            hist.append(dict(t=(n + 1) * dt, K=K1, Ka=Ka1, U=U_tot, Uwall=Uw_new,
                             Wp=float(np.sum(st.wp)), Dtr=cum["Ls"] + cum["Lf"],
                             Dbd=cum["Laxis"] + cum["Lwall"], Lwall=cum["Lwall"],
                             RWU=R_WU, ep_max=float(np.max(st.ep)),
                             vmin=float(np.min(st.v[:, 0])),
                             length=float(np.max(st.x[:, 0]) - np.min(st.x[:, 0])),
                             rmax=float(np.max(st.x[:, 1])),
                             ke_residual=res))
        if n % max(1, nsteps // 10) == 0 or n == nsteps - 1:
            print(f"  step {n}/{nsteps} t={n*dt*1e6:.1f}us ep_max={st.ep.max():.3f} "
                  f"K={K1:.2e} U={U_tot:.2e} Wp={float(np.sum(st.wp)):.2e} "
                  f"wall={time.time()-t0:.1f}s", flush=True)
        if not np.isfinite(K1):
            (outdir / "RUN_STATUS.json").write_text(json.dumps(
                {"termination": "diverged", "step": n, "time": n * dt}, indent=1))
            raise SystemExit("diverged")
    wall = time.time() - t0
    K = kinetic(st)
    Uw_final = wall_potential(st, cfg)
    length, diameter, bulge = feature_sizes(st, cfg)
    err = (abs(length - EXPERIMENT["length"]) / EXPERIMENT["length"]
           + abs(diameter - EXPERIMENT["diameter"]) / EXPERIMENT["diameter"]
           + abs(bulge - EXPERIMENT["bulge"]) / EXPERIMENT["bulge"]) / 3.0
    summary = dict(
        status="completed", material=cfg["material"], dx=h, dt=dt, nsteps=nsteps,
        t_end=nsteps * dt, n_particles=int(len(st.m)), wall_time_s=wall,
        scheme=cfg.get("scheme", "apic"), wall=cfg.get("wall", "penalty"),
        peak_rss_mib=peak_rss_mib(),
        geometry=dict(length=cfg["length"], radius=cfg["radius"]),
        initial_K=0.5 * cfg["V0"] ** 2 * float(np.sum(st.m)),
        final=dict(K=K, U=float(np.sum(st.U)) + Uw_final, U_elastic=float(np.sum(st.U)),
                   U_wall=Uw_final, Wp=float(np.sum(st.wp)),
                   Ka=kinetic_affine(st, h),
                   ep_max=float(st.ep.max()),
                   length=length, diameter=diameter, bulge=bulge,
                   radius_max=float(np.max(st.x[:, 1])),
                   axial_momentum=float(np.sum(st.m * st.v[:, 0])),
                   Wp_trapezoid=float(np.sum(st.wp_trap))),
        experiment=EXPERIMENT,
        mean_error=err,
        cumulative=dict(L_s=cum["Ls"], L_f=cum["Lf"], L_axis=cum["Laxis"],
                        L_wall=cum["Lwall"]),
        transfer_signed=(cfg.get("scheme", "apic") == "flip"),
        dK_tr_cumulative=cum_dK_tr,
        k_wall=float(cfg.get("k_wall", 10.0 * mat_E(st, cfg) / h ** 2)),
        flip_beta=cfg.get("flip_beta"),
        kinetic_identity_worst=worst,
        kinetic_identity_worst_loaded=worst_loaded, vmax=vmax, cp=cp,
    )
    total = (summary["final"]["K"] + summary["final"]["Ka"] + summary["final"]["U"]
             + summary["final"]["Wp"]
             + summary["cumulative"]["L_s"] + summary["cumulative"]["L_f"]
             + summary["cumulative"]["L_axis"] + summary["cumulative"]["L_wall"])
    summary["net_residual_J"] = total - summary["initial_K"]
    summary["diag_frac"] = {k: v / summary["initial_K"] for k, v in DIAG.items()}
    summary["net_residual_frac"] = (total - summary["initial_K"]) / summary["initial_K"]
    (outdir / "config.json").write_text(json.dumps(cfg, indent=1))
    (outdir / "summary.json").write_text(json.dumps(summary, indent=1))
    with open(outdir / "history.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(hist[0]))
        wr.writeheader()
        wr.writerows(hist)
    np.savez(outdir / "fields_final.npz", x=st.x, v=st.v, ep=st.ep, sig=st.sig,
             sigt=st.sigt, m=st.m, V=st.V)
    prof_z = np.linspace(0.0, float(np.max(st.x[:, 0])), 241)
    idx = np.clip(np.searchsorted(prof_z, st.x[:, 0]), 0, len(prof_z) - 1)
    prof_r = np.zeros_like(prof_z)
    np.maximum.at(prof_r, idx, st.x[:, 1])
    with open(outdir / "profile_final.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["z_mm", "r_outer_mm"])
        wr.writerows(np.column_stack((prof_z * 1e3, prof_r * 1e3)))
    print(json.dumps(summary, indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--material", default="copper", choices=sorted(MATERIALS))
    ap.add_argument("--dx", type=float, default=0.2e-3)
    ap.add_argument("--length", type=float, default=25.4e-3)
    ap.add_argument("--radius", type=float, default=3.8e-3)
    ap.add_argument("--V0", type=float, default=190.0)
    ap.add_argument("--cfl", type=float, default=0.1)
    ap.add_argument("--t-end", type=float, default=80.0e-6)
    ap.add_argument("--tail", type=float, default=0.30)
    ap.add_argument("--rdomain", type=float, default=3.0)
    ap.add_argument("--scheme", default="apic", choices=("apic", "pic", "flip"))
    ap.add_argument("--flip-beta", type=float, default=1.0,
                    help="FLIP fraction in the FLIP--PIC blend (1 = pure FLIP)")
    ap.add_argument("--wall-mode", default="penalty", choices=("penalty", "projection"))
    ap.add_argument("--k-wall-factor", type=float, default=None,
                    help="penalty stiffness as factor*E/h_ref^2 (default 10 E/h^2)")
    ap.add_argument("--k-wall-href", type=float, default=None,
                    help="reference spacing used for the penalty stiffness")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--runs-root", default="runs_v2",
                    help="output root under the script directory (runs_v2 default)")
    args = ap.parse_args()
    cfg = dict(material=args.material, dx=args.dx, length=args.length, radius=args.radius,
               V0=args.V0, cfl=args.cfl, t_end=args.t_end, tail=args.tail,
               rdomain=args.rdomain, scheme=args.scheme, wall=args.wall_mode,
               scheme_note="USL quadratic B-spline, mirror axis, hoop term, axis projection",
               constitutive="J2, Jaumann rate, Johnson-Cook hardening and rate factor")
    if args.scheme == "flip":
        cfg["flip_beta"] = args.flip_beta
    if args.k_wall_factor is not None:
        href = args.k_wall_href if args.k_wall_href is not None else args.dx
        cfg["k_wall"] = args.k_wall_factor * MATERIALS[args.material]["E"] / href ** 2
        cfg["k_wall_note"] = (f"{args.k_wall_factor:g} E / h_ref^2 with "
                              f"h_ref = {href * 1e3:g} mm")
    run_id = args.run_id or (f"{args.material}_dx{args.dx*1e3:.2f}mm_cfl{args.cfl:g}"
                             f"_{args.scheme}_{args.wall_mode}")
    run(cfg, pathlib.Path(args.runs_root) / run_id, smoke=args.smoke)


if __name__ == "__main__":
    main()
