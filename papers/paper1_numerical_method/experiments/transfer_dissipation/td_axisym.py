"""Independent 2D axisymmetric explicit MPM (USL, APIC) with per-step energy accounting.

Geometry: x in [0, Lx], r in [0, Lr]. Quadratic B-splines. Nodes with negative
radial index are mirrored into |j| with the radial component of every vector
flipped, matching the production axisymmetric solver. Affine offsets use the raw (pre-mirror)
node coordinate. The hoop impulse -dt (V/r_q) sigma_theta w is added only on
nodes whose mapped radial index is nonzero, with r_q = max(r_p, h/4).

Optional axis projection (production default, grid boundary option):
after the force update the radial nodal velocity on j = 0 is set to zero.

Kinetic identity per step:
    K(v') + D K(C') - K(v) - D K(C) = W - L_s - L_f - L_axis
with D = h^2/4, K(C) = 1/2 sum m_p ||C_p||_F^2, and
    L_s    = 1/2 sum m_p w_pi |pred_pi - y_i|^2            (node frame)
    L_f    = 1/2 sum m_p w_pi |a_pi - v'_p - C'_p d_pi|^2   (particle frame)
    W      = sum_i 1/2 (y_i + a_i^pre) . f_i dt
    L_axis = 1/2 sum_{j=0} m_i (a_i,r^pre)^2
pred_pi is the particle's affine prediction, radial sign flipped on mirrored
nodes; a_pi is the post-projection nodal velocity, radial sign flipped back.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np


def w_quad(t):
    return np.array([0.5 * (1.5 - t) ** 2, 0.75 - (t - 1.0) ** 2, 0.5 * (t - 0.5) ** 2])


def dw_quad(t, dx):
    return np.array([t - 1.5, -2.0 * (t - 1.0), t - 0.5]) / dx


def step(x, v, C, m, V, sig, sig_theta, nx, ny, dx, dt, axis_projection=True):
    """One USL APIC step on the half plane. sig is (n,2,2), sig_theta is (n,)."""
    D = dx ** 2 / 4.0
    n = len(m)
    base = np.floor(x / dx - 0.5).astype(int)
    fx = x / dx - base
    r_q = np.maximum(x[:, 1], 0.25 * dx)
    mom = np.zeros((nx, ny, 2))
    mass = np.zeros((nx, ny))
    force = np.zeros((nx, ny, 2))
    hoop = np.zeros((nx, ny, 2))
    rec = []
    n_mirror = 0
    for p in range(n):
        wx, wy = w_quad(fx[p, 0]), w_quad(fx[p, 1])
        dwx, dwy = dw_quad(fx[p, 0], dx), dw_quad(fx[p, 1], dx)
        for i in range(3):
            for j in range(3):
                raw = base[p] + np.array([i, j])
                mj = raw[1]
                mirror = mj < 0
                if mirror:
                    mj = -mj
                if not (0 <= raw[0] < nx and 0 <= mj < ny):
                    continue
                weight = wx[i] * wy[j]
                dpos = (raw - x[p] / dx) * dx
                grad = np.array([dwx[i] * wy[j], wx[i] * dwy[j]])
                pred = v[p] + C[p] @ dpos
                h = np.zeros(2)
                if mj != 0:
                    h[1] = -dt * (V[p] / r_q[p]) * sig_theta[p] * weight
                impulse = -dt * V[p] * (sig[p] @ grad) + h
                if mirror:
                    pred[1] *= -1
                    impulse[1] *= -1
                    h[1] *= -1
                    n_mirror += 1
                rec.append((p, int(raw[0]), int(mj), weight, dpos, mirror, pred, h))
                mom[raw[0], mj] += weight * m[p] * pred
                mass[raw[0], mj] += weight * m[p]
                force[raw[0], mj] += impulse
                hoop[raw[0], mj] += h
    occ = mass > 0
    y = np.zeros_like(mom)
    y[occ] = mom[occ] / mass[occ][:, None]
    a_pre = y.copy()
    a_pre[occ] += force[occ] / mass[occ][:, None]
    W = float(np.sum((0.5 * (y + a_pre) * force).sum(2), where=occ))
    W_hoop = float(np.sum((0.5 * (y + a_pre) * hoop).sum(2), where=occ))
    a = a_pre.copy()
    L_axis = 0.0
    if axis_projection:
        L_axis = 0.5 * float(np.sum(mass[:, 0] * a_pre[:, 0, 1] ** 2))
        a[:, 0, 1] = 0.0
    v_new = np.zeros_like(v)
    B = np.zeros_like(C)
    L_s = 0.0
    hoop_particle = 0.0
    for p, i, j, weight, dpos, mirror, pred, h in rec:
        aa = a[i, j].copy()
        mid = 0.5 * (y[i, j] + a_pre[i, j])
        if mirror:
            aa[1] *= -1
            mid[1] *= -1
        v_new[p] += weight * aa
        B[p] += weight * np.outer(aa, dpos)
        delta = pred - y[i, j]
        L_s += 0.5 * m[p] * weight * float(np.dot(delta, delta))
        if j != 0:
            hoop_particle += -dt * (V[p] / r_q[p]) * sig_theta[p] * weight * mid[1]
    C_new = B / D
    L_f = 0.0
    for p, i, j, weight, dpos, mirror, pred, h in rec:
        aa = a[i, j].copy()
        if mirror:
            aa[1] *= -1
        resid = aa - v_new[p] - C_new[p] @ dpos
        L_f += 0.5 * m[p] * weight * float(np.dot(resid, resid))
    x_new = x + dt * v_new
    acc = dict(L_s=L_s, L_f=L_f, L_axis=L_axis, W=W, W_hoop=W_hoop, hoop_particle=hoop_particle,
               D=D, n_mirror=n_mirror, hoop_axis=float(np.sum(np.abs(hoop[:, 0, :]))),
               mass=mass, mom=mom, a=a)
    return (x_new, v_new, C_new), acc


def kinetic(q, m):
    return 0.5 * float(np.sum(m[:, None] * q * q))


def kinetic_affine(C, m, D):
    return 0.5 * D * float(np.sum(m[:, None, None] * C * C))


def p2g_full_plane(x, v, C, m, V, sig, nx, ny, dx, dt):
    """Plain P2G on r in (-ny h, ny h), no mirror, no hoop. Node j stored at index j + ny."""
    mom = np.zeros((nx, 2 * ny, 2))
    mass = np.zeros((nx, 2 * ny))
    force = np.zeros((nx, 2 * ny, 2))
    base = np.floor(x / dx - 0.5).astype(int)
    fx = x / dx - base
    for p in range(len(m)):
        wx, wy = w_quad(fx[p, 0]), w_quad(fx[p, 1])
        dwx, dwy = dw_quad(fx[p, 0], dx), dw_quad(fx[p, 1], dx)
        for i in range(3):
            for j in range(3):
                raw = base[p] + np.array([i, j])
                k = raw[1] + ny
                if not (0 <= raw[0] < nx and 0 <= k < 2 * ny):
                    continue
                weight = wx[i] * wy[j]
                dpos = (raw - x[p] / dx) * dx
                grad = np.array([dwx[i] * wy[j], wx[i] * dwy[j]])
                mom[raw[0], k] += weight * m[p] * (v[p] + C[p] @ dpos)
                mass[raw[0], k] += weight * m[p]
                force[raw[0], k] += -dt * V[p] * (sig[p] @ grad)
    return mass, mom, force


def checks():
    """Implementation checks from SPEC.md. Random but seeded."""
    rng = np.random.default_rng(7)
    nx, ny, dx, dt = 16, 10, 0.1, 1e-4
    n = 30
    out = {}

    def random_state():
        x = np.column_stack((rng.uniform(0.4, 1.2, n), np.abs(rng.uniform(-0.05, 0.7, n))))
        v = rng.normal(scale=0.2, size=(n, 2))
        C = rng.normal(scale=1.0, size=(n, 2, 2))
        m = rng.uniform(0.005, 0.02, n)
        V = rng.uniform(1e-4, 5e-4, n)
        sig = rng.normal(scale=1e3, size=(n, 2, 2))
        sig = 0.5 * (sig + sig.transpose(0, 2, 1))
        sig_theta = rng.normal(scale=1e3, size=n)
        return x, v, C, m, V, sig, sig_theta

    # 1. kinetic identity, with and without axis projection, relative to the largest term
    state = random_state()
    x, v, C, m, V, sig, sig_theta = state
    out["n_particles_r_lt_half_h"] = int(np.sum(x[:, 1] < 0.5 * dx))
    for proj in (False, True):
        D = dx ** 2 / 4.0
        before = kinetic(v, m) + kinetic_affine(C, m, D)
        (_, v2, C2), row = step(x, v, C, m, V, sig, sig_theta, nx, ny, dx, dt, axis_projection=proj)
        after = kinetic(v2, m) + kinetic_affine(C2, m, row["D"])
        res = after - before - (row["W"] - row["L_s"] - row["L_f"] - row["L_axis"])
        scale = max(abs(after - before), abs(row["W"]), row["L_s"], row["L_f"], row["L_axis"])
        tag = "proj" if proj else "noproj"
        out[f"identity_{tag}"] = abs(res) / scale
        out[f"L_axis_{tag}"] = row["L_axis"]
        out[f"L_s_{tag}"] = row["L_s"]
        out[f"L_f_{tag}"] = row["L_f"]
        out[f"W_{tag}"] = row["W"]
        out["n_mirror_entries"] = row["n_mirror"]
        if proj:
            # 2. hoop impulse never lands on the axis node
            out["hoop_on_axis"] = row["hoop_axis"]
            # 3. grid hoop work equals the particle-side sum with grid-interpolated midpoint velocity
            out["hoop_work"] = abs(row["W_hoop"] - row["hoop_particle"]) / max(abs(row["W_hoop"]), 1e-300)

    # 4. mirror parity against an explicit full-plane P2G of the particles plus their reflections
    R = np.diag([1.0, -1.0])
    xr = x * np.array([1.0, -1.0])
    vr = v * np.array([1.0, -1.0])
    Cr = np.einsum("ab,pbc,cd->pad", R, C, R)
    sr = np.einsum("ab,pbc,cd->pad", R, sig, R)
    mass_f, mom_f, force_f = p2g_full_plane(np.vstack((x, xr)), np.vstack((v, vr)), np.vstack((C, Cr)),
                                            np.concatenate((m, m)), np.concatenate((V, V)),
                                            np.vstack((sig, sr)), nx, ny, dx, dt)
    zero = np.zeros(n)
    _, row = step(x, v, C, m, V, sig, zero, nx, ny, dx, dt, axis_projection=False)
    # nodes j >= 1: half-plane mirror equals full plane exactly
    dm = np.max(np.abs(row["mass"][:, 1:] - mass_f[:, ny + 1:]))
    dp = np.max(np.abs(row["mom"][:, 1:] - mom_f[:, ny + 1:]))
    # axis node: full plane holds twice the half-plane mass and axial momentum, zero radial momentum
    dm0 = np.max(np.abs(2.0 * row["mass"][:, 0] - mass_f[:, ny]))
    dp0 = np.max(np.abs(2.0 * row["mom"][:, 0, 0] - mom_f[:, ny, 0])) + np.max(np.abs(mom_f[:, ny, 1]))
    out["mirror_parity_mass"] = float(max(dm, dm0)) / float(np.max(mass_f))
    out["mirror_parity_momentum"] = float(max(dp, dp0)) / float(np.max(np.abs(mom_f)))
    # radial velocity the half-plane axis node carries before projection, which the full plane gives as zero
    occ0 = row["mass"][:, 0] > 0
    out["axis_radial_velocity_before_projection"] = float(
        np.max(np.abs(row["mom"][occ0, 0, 1] / row["mass"][occ0, 0])))

    # 5. rigid axial translation, no stress, 128 steps with projection
    x5 = np.column_stack((rng.uniform(0.3, 1.3, n), rng.uniform(0.0, 0.6, n)))
    v5 = np.zeros((n, 2))
    v5[:, 0] = 0.1
    C5 = np.zeros((n, 2, 2))
    m5 = np.full(n, 0.01)
    V5 = np.full(n, 1e-4)
    for _ in range(128):
        (x5, v5, C5), _ = step(x5, v5, C5, m5, V5, np.zeros((n, 2, 2)), np.zeros(n), nx, ny, dx, dt)
    out["rigid"] = float(np.max(np.abs(v5[:, 0] - 0.1)) + np.max(np.abs(v5[:, 1])) + np.max(np.abs(C5)))

    limits = dict(identity_noproj=1e-12, identity_proj=1e-12, hoop_on_axis=1e-300, hoop_work=1e-12,
                  mirror_parity_mass=1e-12, mirror_parity_momentum=1e-12, rigid=1e-12)
    out["limits"] = limits
    out["passed"] = bool(all(out[k] <= lim for k, lim in limits.items())
                         and out["n_mirror_entries"] > 0 and out["n_particles_r_lt_half_h"] > 0)
    return out


if __name__ == "__main__":
    import argparse
    import json
    import pathlib

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    out = pathlib.Path(__file__).parent / "runs" / "td_axisym" / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    chk = checks()
    (out / "config.json").write_text(json.dumps({
        "basis": "quad", "scheme": "apic", "D": "h^2/4", "mirror": "radial sign flip on j<0",
        "hoop": "-dt V/r_q sigma_theta w on mapped j != 0", "r_q": "max(r_p, h/4)",
        "axis_projection": "a_r = 0 on j = 0 after force (production default)",
        "seed": 7, "nx": 16, "ny": 10, "dx": 0.1, "dt": 1e-4, "n": 30}, indent=1))
    (out / "summary.json").write_text(json.dumps({"termination": "completed", "checks": chk}, indent=1))
    print(json.dumps(chk, indent=1))
