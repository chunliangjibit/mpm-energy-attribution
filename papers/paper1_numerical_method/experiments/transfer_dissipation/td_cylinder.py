"""Axisymmetric free elastic cylinder: independent NumPy USL APIC with per-step energy accounting.

Case and algorithm follow the archived G020 ordinary MPM run (see SPEC.md, td_cylinder.py).
The production solver is read for reference only; nothing in mpm/ is imported.

Per step (D = h^2/4):
    K(v') + D K(C') - K(v) - D K(C) = W - L_s - L_f - L_axis
and with E = K + U,  dE = -(L_s + L_f + L_axis) - dK_a + R_WU,  R_WU = W + dU.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import csv
import itertools
import json
import pathlib
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "ordinary_elastic_archive" / "r1"
REF_FIELD = ARCHIVE / "ordinary_reference_fields_20261018_r8" / "q4_n32_fields.npz"
ARCHIVED = {
    (0.0125, 5e-6): "ordinary_time_refinement_20261019_dt500",
    (0.0125, 2.5e-6): "ordinary_time_refinement_20261019_dt250",
    (0.0125, 1.25e-6): "ordinary_time_refinement_20261019_dt125",
    (0.00625, 2.5e-6): "ordinary_spatial_refinement_20261019_dx00625_r1",
    (0.00625, 1.25e-6): "ordinary_cross_refinement_20261019_dx00625_dt125_r1",
}
RADIUS, LENGTH, RHO = 0.1, 0.2, 7800.0
MU, LAME = 8.0e7, 1.2e8
X0 = 0.1
T_END = 2.25e-3
AMP = 5.0e-3


def initial_state(h, affine_start=False):
    nz, nr = int(round(LENGTH / h)), int(round(RADIUS / h))
    s = int(round(X0 / h))
    assert np.isclose(nz * h, LENGTH) and np.isclose(nr * h, RADIUS) and np.isclose(s * h, X0)
    pos = [((s + iz + oz) * h, (ir + rr) * h)
           for iz in range(nz) for ir in range(nr) for oz in (0.25, 0.75) for rr in (0.25, 0.75)]
    x = np.asarray(pos, dtype=np.float64)
    z, r = x[:, 0] - X0, x[:, 1]
    vz = AMP * np.cos(2 * np.pi * z / LENGTH) * (0.5 + 0.5 * np.cos(np.pi * r / RADIUS))
    vr = AMP * np.sin(np.pi * z / LENGTH) * (r / RADIUS)
    V0 = 2.0 * np.pi * r * (h / 2.0) ** 2
    m = RHO * V0
    vz -= float(np.dot(m, vz) / np.sum(m))
    n = len(m)
    C = np.zeros((n, 2, 2))
    if affine_start:
        kz = 2 * np.pi / LENGTH
        C[:, 0, 0] = -AMP * kz * np.sin(kz * z) * (0.5 + 0.5 * np.cos(np.pi * r / RADIUS))
        C[:, 0, 1] = -AMP * np.cos(kz * z) * 0.5 * (np.pi / RADIUS) * np.sin(np.pi * r / RADIUS)
        C[:, 1, 0] = AMP * (np.pi / LENGTH) * np.cos(np.pi * z / LENGTH) * (r / RADIUS)
        C[:, 1, 1] = AMP * np.sin(np.pi * z / LENGTH) / RADIUS
    region = np.zeros(n, dtype=np.int64)
    region[r < 2 * h] = 2
    region[(RADIUS - r < 2 * h) | (z < 2 * h) | (LENGTH - z < 2 * h)] = 1
    return dict(x=x, v=np.column_stack((vz, vr)), C=C, F=np.tile(np.eye(2), (n, 1, 1)),
                Ft=np.ones(n), m=m, V0=V0, region=region)


def stress(F, Ft):
    J = np.linalg.det(F) * Ft
    p = LAME * np.log(J) / J
    left = np.einsum("pab,pcb->pac", F, F)
    sig = MU * (left - np.eye(2)) / J[:, None, None] + p[:, None, None] * np.eye(2)
    sigt = MU * (Ft * Ft - 1.0) / J + p
    return sig, sigt


def elastic_energy_naive(F, Ft, V0):
    """Archived formula. O(1) terms cancel to O(strain^2): relative round-off ~eps/strain^2."""
    logJ = np.log(np.linalg.det(F) * Ft)
    psi = 0.5 * MU * (np.sum(F * F, axis=(1, 2)) + Ft * Ft - 3.0 - 2.0 * logJ) + 0.5 * LAME * logJ ** 2
    return float(np.sum(V0 * psi))


def _x_minus_log1p(x):
    # x - log1p(x) = x^2/2 - x^3/3 + ...; series for small |x|, direct otherwise
    small = np.abs(x) < 1e-3
    xs = np.where(small, x, 0.0)
    ser = xs * xs * (0.5 - xs / 3.0 + xs * xs / 4.0 - xs ** 3 / 5.0 + xs ** 4 / 6.0)
    return np.where(small, ser, x - np.log1p(np.where(small, 0.0, x)))


def elastic_energy(F, Ft, V0):
    """Same energy, written in G = F - I and g = Ft - 1 without O(1) cancellation."""
    G = F - np.eye(2)
    g = Ft - 1.0
    trG = G[:, 0, 0] + G[:, 1, 1]
    detG = G[:, 0, 0] * G[:, 1, 1] - G[:, 0, 1] * G[:, 1, 0]
    d2 = trG + detG
    logJ = np.log1p(d2) + np.log1p(g)
    shear = (2.0 * _x_minus_log1p(d2) - 2.0 * detG + np.sum(G * G, axis=(1, 2))
             + 2.0 * _x_minus_log1p(g) + g * g)
    psi = 0.5 * MU * shear + 0.5 * LAME * logJ ** 2
    return float(np.sum(V0 * psi))


def kin(v, m):
    return 0.5 * float(np.sum(m * np.sum(v * v, axis=1)))


def kin_aff(C, m, D):
    return 0.5 * D * float(np.sum(m * np.sum(C * C, axis=(1, 2))))


def bsp(t):
    return np.stack([0.5 * (1.5 - t) ** 2, 0.75 - (t - 1.0) ** 2, 0.5 * (t - 0.5) ** 2])


def _scatter(idx, val, size):
    return np.bincount(idx, weights=val, minlength=size)


_OI, _OJ = (a.ravel() for a in np.meshgrid(np.arange(3), np.arange(3), indexing="ij"))


def step(st, h, dt, nx, ny):
    """One USL APIC step with axis projection. Returns the new state and the accounting row."""
    x, v, C, F, Ft, m, V0, region = (st[k] for k in ("x", "v", "C", "F", "Ft", "m", "V0", "region"))
    D = h * h / 4.0
    sig, sigt = stress(F, Ft)
    J2 = np.linalg.det(F)
    base = np.floor(x / h - 0.5).astype(np.int64)
    fx = x / h - base
    wx, wy = bsp(fx[:, 0]), bsp(fx[:, 1])
    w = (wx[_OI] * wy[_OJ]).T                                   # (n, 9)
    ri = base[:, 0, None] + _OI[None, :]
    rj = base[:, 1, None] + _OJ[None, :]
    mirror = rj < 0
    mj = np.abs(rj)
    if ri.min() < 1 or ri.max() >= nx - 1 or mj.max() >= ny - 1:
        raise RuntimeError("support reached the grid edge")
    dpos = np.stack((ri - x[:, 0, None] / h, rj - x[:, 1, None] / h), axis=-1) * h   # (n, 9, 2)
    pred = v[:, None, :] + np.einsum("pab,pkb->pka", C, dpos)
    sC = (-dt * V0 * J2 * Ft * 4.0 / (h * h))[:, None, None] * sig
    imp = w[..., None] * np.einsum("pab,pkb->pka", sC, dpos)
    hoop = np.where(mj != 0, w * (-dt * V0 * J2 * Ft / x[:, 1] * sigt)[:, None], 0.0)
    imp[..., 1] += hoop
    sgn = np.where(mirror, -1.0, 1.0)
    pred_node = pred.copy()
    pred_node[..., 1] *= sgn
    imp[..., 1] *= sgn
    node = (ri * ny + mj).ravel()
    size = nx * ny
    wm = (w * m[:, None]).ravel()
    mass = _scatter(node, wm, size)
    mom = np.stack([_scatter(node, wm * pred_node[..., c].ravel(), size) for c in range(2)], axis=1)
    force = np.stack([_scatter(node, imp[..., c].ravel(), size) for c in range(2)], axis=1)
    occ = mass > 0
    y = np.zeros_like(mom)
    y[occ] = mom[occ] / mass[occ, None]
    a_pre = y.copy()
    a_pre[occ] += force[occ] / mass[occ, None]
    W = 0.5 * float(np.sum((y + a_pre) * force))
    axis = np.arange(nx) * ny
    L_axis = 0.5 * float(np.sum(mass[axis] * a_pre[axis, 1] ** 2))
    # radial work credited on the axis nodes, and the P2G-only radial kinetic energy there:
    # L_axis - W_axis = 1/2 sum m y_r^2 exactly, since a_pre = y + f/m
    W_axis = 0.5 * float(np.sum((y[axis, 1] + a_pre[axis, 1]) * force[axis, 1]))
    L_axis_y = 0.5 * float(np.sum(mass[axis] * y[axis, 1] ** 2))
    a = a_pre.copy()
    a[axis, 1] = 0.0
    gv = a[node].reshape(len(m), 9, 2)
    gv[..., 1] *= sgn
    wsum = w.sum(1)
    v_new = np.einsum("pk,pka->pa", w, gv) / wsum[:, None]
    dsum = np.einsum("pk,pka->pa", w, dpos)
    mom2 = np.einsum("pk,pka,pkb->pab", w, dpos, dpos)
    cen = mom2 - np.einsum("pa,pb->pab", dsum, dsum) / wsum[:, None, None]
    Braw = np.einsum("pk,pka,pkb->pab", w, gv, dpos)
    B = Braw - np.einsum("pa,pb->pab", v_new, dsum)
    C_new = B @ np.linalg.inv(cen)
    moment_dev = float(np.max(np.abs(cen - D * np.eye(2)))) / D
    yp = y[node].reshape(len(m), 9, 2)
    Ls_p = 0.5 * np.sum(w * m[:, None] * np.sum((pred_node - yp) ** 2, axis=-1), axis=1)
    L_s = float(np.sum(Ls_p))
    res = gv - v_new[:, None, :] - np.einsum("pab,pkb->pka", C_new, dpos)
    Lf_p = 0.5 * np.sum(w * m[:, None] * np.sum(res * res, axis=-1), axis=1)
    L_f = float(np.sum(Lf_p))
    x_new = x + dt * v_new
    if np.min(x_new[:, 1]) <= 1e-6 * h:
        raise RuntimeError("particle reached the axis")
    F_new = (np.eye(2) + dt * C_new) @ F
    sv = np.linalg.svd(F_new, compute_uv=False)
    Ft_new = Ft * x_new[:, 1] / x[:, 1]
    if sv.min() <= 0.12 or sv.max() >= 4.0 or Ft_new.min() <= 0.15 or Ft_new.max() >= 8.0:
        raise RuntimeError("SVD or hoop clamp would trigger")
    new = dict(x=x_new, v=v_new, C=C_new, F=F_new, Ft=Ft_new, m=m, V0=V0, region=region)
    row = dict(W=W, L_s=L_s, L_f=L_f, L_axis=L_axis, moment_dev=moment_dev, W_axis=W_axis, L_axis_y=L_axis_y,
               L_s_region=np.bincount(region, weights=Ls_p, minlength=3),
               L_f_region=np.bincount(region, weights=Lf_p, minlength=3),
               axis_mass=float(np.sum(mass[axis])), max_axis_vr=float(np.max(np.abs(a_pre[axis, 1]))))
    return new, row


def reference(query):
    """Q4 n32 reference displacement/velocity at material points, same algorithm as the archived test."""
    with np.load(REF_FIELD) as d:
        times = np.asarray(d["times_s"])
        nodes = np.asarray(d["nodes_m"])
        ids = np.asarray(d["element_ids"])
        disp = np.asarray(d["displacement_m"])
        vel = np.asarray(d["velocity_m_s"])
    nz = len(np.unique(nodes[:, 0])) - 1
    nr = len(np.unique(nodes[:, 1])) - 1
    hz, hr = LENGTH / nz, RADIUS / nr
    iz = np.minimum(np.floor(query[:, 0] / hz).astype(int), nz - 1)
    ir = np.minimum(np.floor(query[:, 1] / hr).astype(int), nr - 1)
    a = iz * (nr + 1) + ir
    tz, tr = query[:, 0] / hz - iz, query[:, 1] / hr - ir
    shape = np.column_stack(((1 - tz) * (1 - tr), (1 - tz) * tr, tz * tr, tz * (1 - tr)))
    cell = np.column_stack((a, a + 1, a + nr + 2, a + nr + 1))
    if not np.array_equal(cell, ids[iz * nr + ir][:, (0, 3, 2, 1)]):
        raise AssertionError("reference element ordering changed")
    u = np.einsum("pa,tpad->tpd", shape, disp[:, cell, :])
    vv = np.einsum("pa,tpad->tpd", shape, vel[:, cell, :])
    return times, u, vv


def interp_ref(times, field, t):
    k = int(np.clip(np.searchsorted(times, t) - 1, 0, len(times) - 2))
    s = (t - times[k]) / (times[k + 1] - times[k])
    return (1.0 - s) * field[k] + s * field[k + 1]


def werr(a, b, wts):
    d = a - b
    return float(np.sqrt(np.sum(wts * np.sum(d * d, axis=1)) / np.sum(wts)))


def run_case(h, dt, affine_start, out_dir):
    st = initial_state(h, affine_start)
    nsteps = int(round(T_END / dt))
    assert np.isclose(nsteps * dt, T_END)
    nx = int(np.ceil(0.4 / h)) + 1
    ny = int(np.ceil(0.2 / h)) + 1
    D = h * h / 4.0
    x0, m, V0 = st["x"].copy(), st["m"], st["V0"]
    times, uref, vref = reference(np.column_stack((x0[:, 0] - X0, x0[:, 1])))
    keys = ["step", "time_s", "K", "K_a", "U", "E", "E_rel", "W", "L_s", "L_f", "L_axis", "dK_a", "R_WU",
            "identity_rel", "u_error", "v_error", "radial_momentum", "max_axis_vr", "U_naive", "E_rel_naive", "W_axis", "L_axis_y", "axis_check"]
    hist = {k: np.zeros(nsteps + 1) for k in keys}
    hist["L_s_region"] = np.zeros((nsteps + 1, 3))
    hist["L_f_region"] = np.zeros((nsteps + 1, 3))
    K, Ka, U = kin(st["v"], m), kin_aff(st["C"], m, D), elastic_energy(st["F"], st["Ft"], V0)
    E0 = K + U
    E0_naive = K + elastic_energy_naive(st["F"], st["Ft"], V0)
    worst_moment = 0.0

    def record(i, K, Ka, U, st):
        hist["step"][i] = i
        hist["time_s"][i] = i * dt
        hist["K"][i], hist["K_a"][i], hist["U"][i] = K, Ka, U
        hist["E"][i] = K + U
        hist["E_rel"][i] = (K + U - E0) / E0
        hist["u_error"][i] = werr(st["x"] - x0, interp_ref(times, uref, i * dt), V0)
        hist["v_error"][i] = werr(st["v"], interp_ref(times, vref, i * dt), V0)
        hist["radial_momentum"][i] = float(np.sum(m * st["v"][:, 1]))
        hist["U_naive"][i] = elastic_energy_naive(st["F"], st["Ft"], V0)
        hist["E_rel_naive"][i] = (K + hist["U_naive"][i] - E0_naive) / E0_naive

    record(0, K, Ka, U, st)
    t0 = time.perf_counter()
    for i in range(1, nsteps + 1):
        st, row = step(st, h, dt, nx, ny)
        K1, Ka1, U1 = kin(st["v"], m), kin_aff(st["C"], m, D), elastic_energy(st["F"], st["Ft"], V0)
        lhs = (K1 + Ka1) - (K + Ka)
        rhs = row["W"] - row["L_s"] - row["L_f"] - row["L_axis"]
        scale = max(abs(lhs), abs(row["W"]), row["L_s"], row["L_f"], row["L_axis"])
        for k in ("W", "L_s", "L_f", "L_axis", "max_axis_vr", "W_axis", "L_axis_y", "L_s_region", "L_f_region"):
            hist[k][i] = row[k]
        hist["axis_check"][i] = abs(row["L_axis"] - row["W_axis"] - row["L_axis_y"]) / max(row["L_axis"], 1e-300)
        hist["dK_a"][i] = Ka1 - Ka
        hist["R_WU"][i] = row["W"] + (U1 - U)
        hist["identity_rel"][i] = abs(lhs - rhs) / scale
        worst_moment = max(worst_moment, row["moment_dev"])
        K, Ka, U = K1, Ka1, U1
        record(i, K, Ka, U, st)
    elapsed = time.perf_counter() - t0
    out_dir.mkdir(parents=True, exist_ok=False)
    np.savez(out_dir / "history.npz", **hist)
    np.savez(out_dir / "final_state.npz", **st)
    cum = {k: float(np.sum(hist[k][1:]) / E0)
           for k in ("L_s", "L_f", "L_axis", "dK_a", "R_WU", "W", "W_axis", "L_axis_y")}
    cum["R_WU_off_axis"] = cum["R_WU"] - cum["W_axis"]
    cum["L_s_region"] = (hist["L_s_region"][1:].sum(0) / E0).tolist()
    cum["L_f_region"] = (hist["L_f_region"][1:].sum(0) / E0).tolist()
    cum["after_first_step"] = {k: float(np.sum(hist[k][2:]) / E0) for k in ("L_s", "L_f")}
    summary = dict(h=h, dt=dt, affine_start=affine_start, steps=nsteps, n_particles=len(m), E0=E0,
                   courant=dt * np.sqrt((LAME + 2 * MU) / RHO) / h,
                   E_rel_final=float(hist["E_rel"][-1]), v_error_final=float(hist["v_error"][-1]),
                   v_error_max=float(np.max(hist["v_error"])), u_error_final=float(hist["u_error"][-1]),
                   cum_over_E0=cum,
                   first_step_over_E0={k: float(hist[k][1] / E0) for k in ("L_s", "L_f", "L_axis", "dK_a", "R_WU")},
                   decomposition_residual=float(hist["E_rel"][-1] - (-cum["L_s"] - cum["L_f"] - cum["L_axis"]
                                                                     - cum["dK_a"] + cum["R_WU"])),
                   identity_rel_max=float(np.max(hist["identity_rel"][1:])),
                   axis_check_max=float(np.max(hist["axis_check"][1:])),
                   region_mass_fraction=(np.bincount(st["region"], weights=m, minlength=3) / np.sum(m)).tolist(),
                   moment_dev_max=worst_moment, elapsed_s=elapsed)
    arch = ARCHIVED.get((h, dt))
    if arch is not None and not affine_start:
        with open(ARCHIVE / arch / "history.csv") as fh:
            rows = list(csv.DictReader(fh))
        ea = np.array([float(r["E_rel"]) for r in rows])
        va = np.array([float(r["v_error_m_s"]) for r in rows])
        ka = np.array([float(r["K_trans_J"]) for r in rows])
        ua = np.array([float(r["U_elastic_J"]) for r in rows])
        # round-off floor of the archived U formula: eps * (|F|^2 + Ft^2 + 3 + 2|logJ|) * mu/2 per unit volume
        floor = float(np.finfo(float).eps * 0.5 * MU * 8.0 * np.sum(V0))
        summary["archive"] = dict(name=arch, rows=len(rows),
                                  K_max_rel_diff=float(np.max(np.abs(ka - hist["K"]) / ka)),
                                  v_error_max_rel_diff=float(np.max(np.abs(va - hist["v_error"]) / np.abs(va))),
                                  U_naive_max_abs_diff=float(np.max(np.abs(ua - hist["U_naive"]))),
                                  U_naive_roundoff_bound=floor,
                                  E_rel_naive_max_abs_diff=float(np.max(np.abs(ea - hist["E_rel_naive"]))),
                                  E_rel_stable_vs_archive_max_abs_diff=float(np.max(np.abs(ea - hist["E_rel"]))))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def cases(group):
    if group == "smoke":
        return [(0.0125, 5e-6, False)]
    hs = (0.025, 0.0125, 0.00625, 0.003125)
    dts = (5e-6, 2.5e-6, 1.25e-6, 6.25e-7)
    out = [(h, dt, False) for h, dt in itertools.product(hs, dts)]
    out += [(0.0125, dt, True) for dt in dts]
    # heaviest first so the pool finishes evenly
    return sorted(out, key=lambda c: -(LENGTH / c[0]) * (RADIUS / c[0]) / c[1])


def _worker(args):
    h, dt, aff, root = args
    tag = f"h{h:g}_dt{dt:g}" + ("_affine" if aff else "")
    s = run_case(h, dt, aff, pathlib.Path(root) / tag)
    return tag, s


if __name__ == "__main__":
    import argparse
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--group", choices=("smoke", "full"), required=True)
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    root = HERE / "runs" / "td_cylinder" / args.run_id
    root.mkdir(parents=True, exist_ok=False)
    todo = cases(args.group)
    (root / "config.json").write_text(json.dumps(dict(
        group=args.group, cases=todo, R=RADIUS, L=LENGTH, rho=RHO, mu=MU, lame=LAME, t_end=T_END, amp=AMP,
        ppc="2x2 midpoint", scheme="USL APIC quad, MLS stress, axis projection on", reference=str(REF_FIELD)),
        indent=1))
    with mp.get_context("spawn").Pool(min(args.procs, 4)) as pool:
        results = dict(pool.map(_worker, [(h, dt, a, str(root)) for h, dt, a in todo], chunksize=1))
    (root / "summary.json").write_text(json.dumps({"termination": "completed", "cases": results}, indent=1))
    for tag, s in results.items():
        print(tag, json.dumps({k: s[k] for k in ("E_rel_final", "identity_rel_max", "moment_dev_max", "decomposition_residual")}),
              json.dumps(s.get("archive", {})))
