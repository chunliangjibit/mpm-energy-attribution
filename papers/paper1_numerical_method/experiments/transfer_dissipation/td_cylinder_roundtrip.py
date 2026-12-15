"""Free cylinder: repeated force-free round trips (dt = 0) from states of the r2 runs (SPEC.md, td_cylinder_roundtrip)."""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import pathlib

import numpy as np

import td_cylinder as tc

HERE = pathlib.Path(__file__).resolve().parent
DTS = (5e-6, 2.5e-6, 1.25e-6, 6.25e-7)
TIMES = (1.125e-3, 2.25e-3)
KMAX = 400


def roundtrips(st, h, nx, ny, kmax=KMAX):
    m = st["m"]
    K = [tc.kin(st["v"], m)]
    L = []
    for _ in range(kmax):
        st, row = tc.step(st, h, 0.0, nx, ny)
        L.append(row["L_s"] + row["L_f"])
        K.append(tc.kin(st["v"], m))
    K, L = np.array(K), np.array(L)
    return L / K[:-1], K / K[0]


def run(h, dt, out_dir):
    st = tc.initial_state(h)
    nx, ny = int(np.ceil(0.4 / h)) + 1, int(np.ceil(0.2 / h)) + 1
    marks = {int(round(t / dt)): t for t in TIMES}
    res = {}
    for i in range(1, max(marks) + 1):
        st, _ = tc.step(st, h, dt, nx, ny)
        if i in marks:
            r, k = roundtrips(st, h, nx, ny)
            res[f"t{marks[i]*1e3:g}ms"] = dict(ratio=r.tolist(), K_over_K0=k.tolist())
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "result.json").write_text(json.dumps(dict(h=h, dt=dt, kmax=KMAX, cases=res, termination="completed")))
    return h, dt


def _worker(a):
    h, dt, root = a
    try:
        return run(h, dt, pathlib.Path(root) / f"h{h:g}_dt{dt:g}")
    except Exception as exc:
        return h, dt, repr(exc)


if __name__ == "__main__":
    import argparse
    import multiprocessing as mp

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--hs", type=float, nargs="+", default=[0.00625, 0.003125])
    ap.add_argument("--procs", type=int, default=2)
    args = ap.parse_args()
    root = HERE / "runs" / "td_cylinder_roundtrip" / args.run_id
    root.mkdir(parents=True, exist_ok=False)
    todo = sorted([(h, dt, str(root)) for h in args.hs for dt in DTS], key=lambda c: -1 / (c[0] ** 2 * c[1]))
    (root / "config.json").write_text(json.dumps(dict(cases=[c[:2] for c in todo], times=TIMES, kmax=KMAX), indent=1))
    with mp.get_context("spawn").Pool(min(args.procs, 3)) as pool:
        for r in pool.imap_unordered(_worker, todo):
            print(r, flush=True)
    print("ALL DONE", flush=True)
