"""Free cylinder: linearised step matrix about the rest state, with particles frozen at x0 (SPEC.md).

State per particle: v (2), C (4), F - I (4), Ft - 1 (1). The matrix is built column by column with
central differences of td_cylinder.step, which is not modified. Energy E = K + U uses the exact
quadratic form of U at rest (per-particle Hessian by central differences of td_cylinder.elastic_energy).
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import pathlib
import time

import numpy as np

import td_cylinder as tc

HERE = pathlib.Path(__file__).resolve().parent
R2 = HERE / "runs" / "td_cylinder" / "r2"
NV = 11


def pack(st):
    n = len(st["m"])
    return np.concatenate([st["v"].ravel(), st["C"].reshape(n, 4).ravel(),
                           (st["F"] - np.eye(2)).reshape(n, 4).ravel(), st["Ft"] - 1.0])


def unpack(s, base):
    n = len(base["m"])
    st = dict(base)
    st["v"] = s[:2 * n].reshape(n, 2)
    st["C"] = s[2 * n:6 * n].reshape(n, 2, 2)
    st["F"] = np.eye(2) + s[6 * n:10 * n].reshape(n, 2, 2)
    st["Ft"] = 1.0 + s[10 * n:]
    return st


def lin_step(s, base, h, dt, nx, ny):
    new, _ = tc.step(unpack(s, base), h, dt, nx, ny)
    return pack(new)


def build(h, dt, eps=1e-7):
    base = tc.initial_state(h)
    nx, ny = int(np.ceil(0.4 / h)) + 1, int(np.ceil(0.2 / h)) + 1
    n = len(base["m"])
    rest = pack(dict(base, v=np.zeros((n, 2)), C=np.zeros((n, 2, 2)), F=np.tile(np.eye(2), (n, 1, 1)),
                     Ft=np.ones(n)))
    dim = NV * n
    M = np.empty((dim, dim))
    for j in range(dim):
        e = np.zeros(dim)
        e[j] = eps
        M[:, j] = (lin_step(rest + e, base, h, dt, nx, ny) - lin_step(rest - e, base, h, dt, nx, ny)) / (2 * eps)
    return M, base, pack(base)


def energy_form(base, eps=1e-5):
    """Block-diagonal quadratic form Q with E(s) = 1/2 s^T Q s at rest (K_a excluded)."""
    n = len(base["m"])
    Hs = np.zeros((5, 5))
    one = np.ones(1)

    def u(z):
        F = np.eye(2) + z[:4].reshape(1, 2, 2)
        return tc.elastic_energy(F, 1.0 + z[4:5], one)

    for a in range(5):
        for b in range(5):
            ea, eb = np.eye(5)[a] * eps, np.eye(5)[b] * eps
            Hs[a, b] = (u(ea + eb) - u(ea - eb) - u(-ea + eb) + u(-ea - eb)) / (4 * eps * eps)
    return Hs, n


def energy(s, base, Hs):
    n = len(base["m"])
    v = s[:2 * n].reshape(n, 2)
    z = np.column_stack([s[6 * n:10 * n].reshape(n, 4), s[10 * n:]])
    return 0.5 * float(np.sum(base["m"] * np.sum(v * v, 1))) + 0.5 * float(np.sum(base["V0"] * np.einsum("pa,ab,pb->p", z, Hs, z)))


def analyse(h, dt, out_dir, real_tol=1e-9):
    t0 = time.perf_counter()
    M, base, s0 = build(h, dt)
    Hs, n = energy_form(base)
    t_build = time.perf_counter() - t0
    nsteps = int(round(tc.T_END / dt))
    E0 = energy(s0, base, Hs)
    # direct propagation of the linear map
    hist_E = np.empty(nsteps + 1)
    s = s0.copy()
    hist_E[0] = E0
    for i in range(1, nsteps + 1):
        s = M @ s
        hist_E[i] = energy(s, base, Hs)
    lam, V = np.linalg.eig(M)
    t_eig = time.perf_counter() - t0 - t_build
    c = np.linalg.solve(V, s0.astype(complex))
    real = np.abs(lam.imag) < real_tol
    live = np.abs(lam) > 1e-8
    sets = {"real": real & live, "osc": (~real) & live}
    parts = {}
    for name, sel in sets.items():
        E_t = []
        for k in (0, nsteps):
            sk = (V[:, sel] @ (c[sel] * lam[sel] ** k)).real
            E_t.append(energy(sk, base, Hs) / E0)
        parts[name] = dict(count=int(sel.sum()), E_start=E_t[0], E_end=E_t[1])
    s_end = (V[:, live] @ (c[live] * lam[live] ** nsteps)).real
    lin_end = energy(s_end, base, Hs) / E0 - 1.0
    al = np.abs(lam)
    w0 = np.abs(c) ** 2 * np.real(np.sum(np.conj(V) * V, 0))  # Euclidean weight, for orientation only
    # per-mode energy at start and end: one representative per conjugate pair
    rep = live & (lam.imag >= -real_tol)
    idx = np.where(rep)[0]
    fac = np.where(lam[idx].imag > real_tol, 2.0, 1.0)
    e_mode = np.zeros((2, len(idx)))
    for col, k in enumerate((0, nsteps)):
        for b in range(0, len(idx), 256):
            jj = idx[b:b + 256]
            S = (V[:, jj] * (c[jj] * lam[jj] ** k)).real * fac[b:b + 256]
            e_mode[col, b:b + 256] = [energy(S[:, q], base, Hs) / E0 for q in range(S.shape[1])]
    res = dict(h=h, dt=dt, dim=int(M.shape[0]), steps=nsteps, E0_linear=E0,
               E_rel_end_propagated=float(hist_E[-1] / E0 - 1.0), E_rel_end_modal=float(lin_end),
               parts=parts,
               n_real_slow=int(np.sum(real & (al > 0.5))), n_real_slow_099=int(np.sum(real & (al > 0.99))),
               n_osc=int(np.sum(~real & live)), n_unit=int(np.sum(np.abs(lam - 1) < 1e-9)),
               max_abs_lambda=float(al.max()),
               t_build_s=t_build, t_eig_s=t_eig)
    with np.load(R2 / f"h{h:g}_dt{dt:g}" / "history.npz") as r2:
        res["E_rel_end_r2"] = float(r2["E_rel"][-1])
        res["E_rel_r2_at_steps"] = r2["E_rel"][:: max(1, nsteps // 50)].tolist()
    out_dir.mkdir(parents=True, exist_ok=False)
    res["mode_energy_sum_start"] = float(e_mode[0].sum())
    res["mode_energy_sum_end"] = float(e_mode[1].sum())
    np.savez(out_dir / "spectrum.npz", lam=lam, coef_abs2=np.abs(c) ** 2, weight=w0, E_hist=hist_E / E0 - 1.0,
             mode_lam=lam[idx], mode_e_start=e_mode[0], mode_e_end=e_mode[1])
    (out_dir / "summary.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--h", type=float, default=0.0125)
    ap.add_argument("--dts", type=float, nargs="+", default=[5e-6, 2.5e-6, 1.25e-6, 6.25e-7])
    args = ap.parse_args()
    root = HERE / "runs" / "td_cylinder_linear" / args.run_id
    root.mkdir(parents=True, exist_ok=False)
    (root / "config.json").write_text(json.dumps(vars(args), indent=1))
    allres = {}
    for dt in args.dts:
        tag = f"h{args.h:g}_dt{dt:g}"
        try:
            r = analyse(args.h, dt, root / tag)
            r["termination"] = "completed"
        except Exception as exc:
            r = dict(termination=f"error: {exc!r}")
        allres[tag] = r
        print(tag, json.dumps({k: r.get(k) for k in ("termination", "E_rel_end_propagated", "E_rel_end_modal",
                                                     "E_rel_end_r2", "n_real_slow", "parts")}), flush=True)
    (root / "summary.json").write_text(json.dumps({"termination": "completed", "cases": allres}, indent=1))
