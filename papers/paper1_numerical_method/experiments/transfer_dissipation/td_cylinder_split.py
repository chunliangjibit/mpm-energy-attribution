"""Free cylinder: split of the gather residual by order in dt, and restart swaps (SPEC.md, td_cylinder_split).

The state update is td_cylinder.step itself, so every run reproduces r2. The split is computed
from the same pre-step state. With frozen particles the G2P residual is linear in the nodal velocity,
and the axis projection is linear, so with a0 = Pi(y) and a1 = Pi(f/m):
    L_f = L_f0 + L_x + L_q,  L_f0 = 1/2 sum m w |r0|^2,  L_x = sum m w r0.r1,  L_q = 1/2 sum m w |r1|^2.
L_s + L_f0 is the loss of the same step without force, a function of the state alone.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

import csv
import json
import pathlib
import time

import numpy as np

import td_cylinder as tc

HERE = pathlib.Path(__file__).resolve().parent
R2 = HERE / "runs" / "td_cylinder" / "r2"
HS = (0.025, 0.0125, 0.00625, 0.003125)
DTS = (5e-6, 2.5e-6, 1.25e-6, 6.25e-7)
T_SWAP = 1.125e-3
SWAPS = [(h, a, b) for h in (0.00625, 0.003125) for a, b in ((5e-6, 6.25e-7), (6.25e-7, 5e-6))]


def grid_dims(h):
    return int(np.ceil(0.4 / h)) + 1, int(np.ceil(0.2 / h)) + 1


def split(st, h, dt, nx, ny):
    """Gather-residual split of the step td_cylinder.step would take from st (same P2G and force)."""
    x, v, C, F, Ft, m, V0, region = (st[k] for k in ("x", "v", "C", "F", "Ft", "m", "V0", "region"))
    sig, sigt = tc.stress(F, Ft)
    J2 = np.linalg.det(F)
    base = np.floor(x / h - 0.5).astype(np.int64)
    fx = x / h - base
    wx, wy = tc.bsp(fx[:, 0]), tc.bsp(fx[:, 1])
    w = (wx[tc._OI] * wy[tc._OJ]).T
    ri = base[:, 0, None] + tc._OI[None, :]
    rj = base[:, 1, None] + tc._OJ[None, :]
    mirror = rj < 0
    mj = np.abs(rj)
    dpos = np.stack((ri - x[:, 0, None] / h, rj - x[:, 1, None] / h), axis=-1) * h
    pred = v[:, None, :] + np.einsum("pab,pkb->pka", C, dpos)
    sC = (-dt * V0 * J2 * Ft * 4.0 / (h * h))[:, None, None] * sig
    imp = w[..., None] * np.einsum("pab,pkb->pka", sC, dpos)
    imp[..., 1] += np.where(mj != 0, w * (-dt * V0 * J2 * Ft / x[:, 1] * sigt)[:, None], 0.0)
    sgn = np.where(mirror, -1.0, 1.0)
    pred[..., 1] *= sgn
    imp[..., 1] *= sgn
    node = (ri * ny + mj).ravel()
    size = nx * ny
    wm = (w * m[:, None]).ravel()
    mass = tc._scatter(node, wm, size)
    mom = np.stack([tc._scatter(node, wm * pred[..., c].ravel(), size) for c in range(2)], axis=1)
    force = np.stack([tc._scatter(node, imp[..., c].ravel(), size) for c in range(2)], axis=1)
    occ = mass > 0
    a0 = np.zeros_like(mom)
    a1 = np.zeros_like(mom)
    a0[occ] = mom[occ] / mass[occ, None]
    a1[occ] = force[occ] / mass[occ, None]
    axis = np.arange(nx) * ny
    a0[axis, 1] = 0.0
    a1[axis, 1] = 0.0
    wsum = w.sum(1)
    dsum = np.einsum("pk,pka->pa", w, dpos)
    cen = np.einsum("pk,pka,pkb->pab", w, dpos, dpos) - np.einsum("pa,pb->pab", dsum, dsum) / wsum[:, None, None]
    icen = np.linalg.inv(cen)

    def resid(a):
        gv = a[node].reshape(len(m), 9, 2)
        gv[..., 1] *= sgn
        vn = np.einsum("pk,pka->pa", w, gv) / wsum[:, None]
        B = np.einsum("pk,pka,pkb->pab", w, gv, dpos) - np.einsum("pa,pb->pab", vn, dsum)
        return gv - vn[:, None, :] - np.einsum("pab,pkb->pka", B @ icen, dpos)

    r0, r1 = resid(a0), resid(a1)
    wmp = w * m[:, None]
    parts = {"L_f0": 0.5 * np.sum(wmp * np.sum(r0 * r0, -1), 1),
             "L_x": np.sum(wmp * np.sum(r0 * r1, -1), 1),
             "L_q": 0.5 * np.sum(wmp * np.sum(r1 * r1, -1), 1)}
    out = {k: float(np.sum(p)) for k, p in parts.items()}
    for k, p in parts.items():
        out[k + "_region"] = np.bincount(region, weights=p, minlength=3)
    return out


KEYS = ("K", "L_s", "L_f", "L_f0", "L_x", "L_q", "E")
RKEYS = ("L_s_region", "L_f0_region", "L_x_region", "L_q_region")


def run(h, dt_a, dt_b, t_swap, out_dir):
    """Run to t_end with dt_a, switching to dt_b at t_swap (dt_b == dt_a: no switch)."""
    st = tc.initial_state(h)
    nx, ny = grid_dims(h)
    D = h * h / 4.0
    m, V0 = st["m"], st["V0"]
    n_a = int(round(t_swap / dt_a))
    n_b = int(round((tc.T_END - t_swap) / dt_b))
    assert np.isclose(n_a * dt_a + n_b * dt_b, tc.T_END)
    dts = [dt_a] * n_a + [dt_b] * n_b
    n = len(dts)
    hist = {k: np.zeros(n + 1) for k in KEYS + ("time_s", "dt", "split_rel")}
    for k in RKEYS:
        hist[k] = np.zeros((n + 1, 3))
    hist["K"][0] = tc.kin(st["v"], m)
    hist["E"][0] = hist["K"][0] + tc.elastic_energy(st["F"], st["Ft"], V0)
    t = 0.0
    t0 = time.perf_counter()
    for i, dt in enumerate(dts, start=1):
        sp = split(st, h, dt, nx, ny)
        st, row = tc.step(st, h, dt, nx, ny)
        t += dt
        hist["time_s"][i], hist["dt"][i] = t, dt
        hist["K"][i] = tc.kin(st["v"], m)
        hist["E"][i] = hist["K"][i] + tc.elastic_energy(st["F"], st["Ft"], V0)
        hist["L_s"][i], hist["L_f"][i] = row["L_s"], row["L_f"]
        for k in ("L_f0", "L_x", "L_q"):
            hist[k][i] = sp[k]
            hist[k + "_region"][i] = sp[k + "_region"]
        hist["L_s_region"][i] = row["L_s_region"]
        hist["split_rel"][i] = abs(sp["L_f0"] + sp["L_x"] + sp["L_q"] - row["L_f"]) / row["L_f"]
    elapsed = time.perf_counter() - t0
    out_dir.mkdir(parents=True, exist_ok=False)
    np.savez(out_dir / "history.npz", **hist)
    with open(out_dir / "history.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(("step", "time_s", "dt") + KEYS)
        for i in range(n + 1):
            wr.writerow([i, hist["time_s"][i], hist["dt"][i]] + [hist[k][i] for k in KEYS])
    E0 = hist["E"][0]
    s = dict(h=h, dt_a=dt_a, dt_b=dt_b, t_swap=t_swap if dt_a != dt_b else None, steps=n, E0=E0,
             E_rel_final=float(hist["E"][-1] / E0 - 1.0),
             cum_over_E0={k: float(hist[k][1:].sum() / E0) for k in ("L_s", "L_f", "L_f0", "L_x", "L_q")},
             cum_region_over_E0={k: (hist[k][1:].sum(0) / E0).tolist() for k in RKEYS},
             split_rel_max=float(hist["split_rel"][1:].max()), elapsed_s=elapsed, termination="completed")
    if dt_a == dt_b:
        with np.load(R2 / f"h{h:g}_dt{dt_a:g}" / "history.npz") as r2:
            s["r2_max_rel_diff"] = {k: float(np.max(np.abs(hist[k][1:] - r2[k][1:]) / np.abs(r2[k][1:])))
                                    for k in ("K", "L_s", "L_f")}
    (out_dir / "summary.json").write_text(json.dumps(s, indent=1))
    return s


def cases(group):
    if group == "smoke":
        return [(0.0125, 5e-6, 5e-6)]
    out = [(h, dt, dt) for h in HS for dt in DTS] + SWAPS
    return sorted(out, key=lambda c: -(1 / c[0] ** 2) / min(c[1], c[2]))


def _worker(args):
    h, a, b, root = args
    tag = f"h{h:g}_dt{a:g}" + (f"_to{b:g}" if a != b else "")
    try:
        return tag, run(h, a, b, T_SWAP, pathlib.Path(root) / tag)
    except Exception as exc:  # keep failed cases visible
        return tag, dict(termination=f"error: {exc!r}")


if __name__ == "__main__":
    import argparse
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--group", choices=("smoke", "full"), required=True)
    ap.add_argument("--procs", type=int, default=3)
    args = ap.parse_args()
    root = HERE / "runs" / "td_cylinder_split" / args.run_id
    root.mkdir(parents=True, exist_ok=False)
    todo = cases(args.group)
    (root / "config.json").write_text(json.dumps(dict(group=args.group, cases=todo, t_swap=T_SWAP,
                                                      base="td_cylinder.step (r2 case)"), indent=1))
    with mp.get_context("spawn").Pool(min(args.procs, 3)) as pool:
        res = dict(pool.map(_worker, [c + (str(root),) for c in todo], chunksize=1))
    (root / "summary.json").write_text(json.dumps({"termination": "completed", "cases": res}, indent=1))
    for tag, s in res.items():
        print(tag, s.get("termination"), s.get("split_rel_max"), s.get("r2_max_rel_diff"))
