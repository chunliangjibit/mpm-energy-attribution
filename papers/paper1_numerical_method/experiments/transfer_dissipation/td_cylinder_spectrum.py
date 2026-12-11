"""Wavenumber spectra of the particle velocity field in the axisymmetric cylinder (see SPEC.md, td_cylinder_spectrum).

Imports the solver from td_cylinder.py unchanged; only the step loop is repeated here to take snapshots.
Particles are arranged on their initial (2 nz, 2 nr) lattice. With u = sqrt(m/2) v the spectra satisfy
sum_k S(k) = sum_p m_p |v_p|^2 / 2 (Parseval, unwindowed).
  z: real FFT per row (plus a Hann-windowed version), wavenumber k = 2 pi n / L, Nyquist k h = 2 pi.
  r: orthonormal DCT-II per column, wavenumber k = pi n / R, Nyquist k h = 2 pi.
"""
import td_cylinder as tc  # sets thread env vars to 1 at import

import json
import pathlib
import time

import numpy as np
from scipy.fft import dct

HERE = pathlib.Path(__file__).resolve().parent
R2 = HERE / "runs" / "td_cylinder" / "r2"
SNAP_MS = [0.25 * i for i in range(10)]
CASES = [(0.003125, 6.25e-7), (0.00625, 6.25e-7), (0.003125, 5e-6), (0.00625, 5e-6)]


def lattice(a, h):
    nz, nr = int(round(tc.LENGTH / h)), int(round(tc.RADIUS / h))
    return a.reshape(nz, nr, 2, 2).transpose(0, 2, 1, 3).reshape(2 * nz, 2 * nr)


def spectra(v, m, h):
    """Return dict of energy spectra and high-wavenumber fractions for one snapshot."""
    w = np.sqrt(0.5 * m)
    uz, ur = lattice(w * v[:, 0], h), lattice(w * v[:, 1], h)
    Nz, Nr = uz.shape
    total = float(np.sum(uz ** 2 + ur ** 2))
    # z direction, rows along axis 0
    wk = np.full(Nz // 2 + 1, 2.0)
    wk[0] = 1.0
    wk[-1] = 1.0  # Nz even
    Sz = np.zeros(Nz // 2 + 1)
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(Nz) / Nz)
    hann_norm = np.sqrt(Nz / np.sum(hann ** 2))
    Sz_hann = np.zeros_like(Sz)
    for u in (uz, ur):
        X = np.fft.rfft(u, axis=0)
        Sz += wk * np.sum(np.abs(X) ** 2, axis=1) / Nz
        Xh = np.fft.rfft(u * (hann * hann_norm)[:, None], axis=0)
        Sz_hann += wk * np.sum(np.abs(Xh) ** 2, axis=1) / Nz
    kz_h = 2 * np.pi * np.arange(Nz // 2 + 1) / tc.LENGTH * h
    # r direction, columns along axis 1
    Sr = np.zeros(Nr)
    for u in (uz, ur):
        Sr += np.sum(dct(u, type=2, axis=1, norm="ortho") ** 2, axis=0)
    kr_h = np.pi * np.arange(Nr) / tc.RADIUS * h

    def frac(S, kh, cut):
        return float(np.sum(S[kh > cut]) / np.sum(S))

    return dict(total=total, Sz=Sz, Sz_hann=Sz_hann, kz_h=kz_h, Sr=Sr, kr_h=kr_h,
                parseval_z=abs(float(np.sum(Sz)) - total) / total,
                parseval_r=abs(float(np.sum(Sr)) - total) / total,
                fz_hi=frac(Sz, kz_h, np.pi / 2), fz_hi_hann=frac(Sz_hann, kz_h, np.pi / 2),
                fz_pp=frac(Sz, kz_h, np.pi), fz_pp_hann=frac(Sz_hann, kz_h, np.pi),
                fr_hi=frac(Sr, kr_h, np.pi / 2), fr_pp=frac(Sr, kr_h, np.pi))


def run_case(h, dt, out_dir):
    st = tc.initial_state(h)
    nsteps = int(round(tc.T_END / dt))
    nx = int(np.ceil(0.4 / h)) + 1
    ny = int(np.ceil(0.2 / h)) + 1
    m = st["m"]
    snap_steps = sorted({int(round(t * 1e-3 / dt)) for t in SNAP_MS})
    K = np.zeros(nsteps + 1)
    Ls, Lf = np.zeros(nsteps + 1), np.zeros(nsteps + 1)
    K[0] = tc.kin(st["v"], m)
    snaps = {0: spectra(st["v"], m, h)}
    t0 = time.perf_counter()
    for i in range(1, nsteps + 1):
        st, row = tc.step(st, h, dt, nx, ny)
        K[i], Ls[i], Lf[i] = tc.kin(st["v"], m), row["L_s"], row["L_f"]
        if i in snap_steps:
            snaps[i] = spectra(st["v"], m, h)
    elapsed = time.perf_counter() - t0
    ratio = np.full(nsteps + 1, np.nan)
    ratio[1:] = (Ls[1:] + Lf[1:]) / K[:-1]
    ref = np.load(R2 / f"h{h:g}_dt{dt:g}" / "history.npz")
    r2_diff = {k: float(np.max(np.abs(a - ref[k]) / np.maximum(np.abs(ref[k]), 1e-300)))
               for k, a in (("K", K), ("L_s", Ls), ("L_f", Lf))}
    rows = []
    for i in snap_steps:
        js = [j for j in (i, i + 1) if 1 <= j <= nsteps]
        s = snaps[i]
        rows.append(dict(step=i, time_ms=i * dt * 1e3, LK_per_step=float(np.mean(ratio[js])),
                         **{k: s[k] for k in ("total", "parseval_z", "parseval_r", "fz_hi", "fz_hi_hann",
                                              "fz_pp", "fz_pp_hann", "fr_hi", "fr_pp")}))
    out_dir.mkdir(parents=True, exist_ok=False)
    np.savez(out_dir / "spectra.npz", steps=np.array(snap_steps), kz_h=snaps[0]["kz_h"], kr_h=snaps[0]["kr_h"],
             Sz=np.array([snaps[i]["Sz"] for i in snap_steps]),
             Sz_hann=np.array([snaps[i]["Sz_hann"] for i in snap_steps]),
             Sr=np.array([snaps[i]["Sr"] for i in snap_steps]), K=K, L_s=Ls, L_f=Lf)
    summary = dict(h=h, dt=dt, steps=nsteps, n_particles=len(m), r2_max_rel_diff=r2_diff,
                   parseval_max=max(max(r["parseval_z"], r["parseval_r"]) for r in rows),
                   snapshots=rows, elapsed_s=elapsed)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def _worker(args):
    h, dt, root = args
    tag = f"h{h:g}_dt{dt:g}"
    return tag, run_case(h, dt, pathlib.Path(root) / tag)


if __name__ == "__main__":
    import argparse
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    root = HERE / "runs" / "td_cylinder_spectrum" / args.run_id
    root.mkdir(parents=True, exist_ok=False)
    (root / "config.json").write_text(json.dumps(dict(cases=CASES, snapshots_ms=SNAP_MS, r2=str(R2),
                                                       f_hi_cut="k h > pi/2", f_pp_cut="k h > pi"), indent=1))
    with mp.get_context("spawn").Pool(min(args.procs, 4)) as pool:
        results = dict(pool.map(_worker, [(h, dt, str(root)) for h, dt in CASES], chunksize=1))
    (root / "summary.json").write_text(json.dumps({"termination": "completed", "cases": results}, indent=1))
    for tag, s in results.items():
        print(tag, json.dumps(s["r2_max_rel_diff"]), "parseval", s["parseval_max"])
