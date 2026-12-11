"""Error of the Q4 n32 reference field used by td_cylinder (spec: SPEC.md, q4_ref_check)."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import pathlib

import numpy as np

import td_cylinder as tc

REF_DIR = tc.REF_FIELD.parent
FILES = {16: REF_DIR / "q4_n16_fields.npz", 32: REF_DIR / "q4_n32_fields.npz"}


def reference_from(path, query):
    """Same bilinear interpolation as td_cylinder.reference, with the field file as a parameter."""
    with np.load(path) as d:
        times = np.asarray(d["times_s"]); nodes = np.asarray(d["nodes_m"]); ids = np.asarray(d["element_ids"])
        disp = np.asarray(d["displacement_m"]); vel = np.asarray(d["velocity_m_s"])
    nz = len(np.unique(nodes[:, 0])) - 1; nr = len(np.unique(nodes[:, 1])) - 1
    hz, hr = tc.LENGTH / nz, tc.RADIUS / nr
    iz = np.minimum(np.floor(query[:, 0] / hz).astype(int), nz - 1)
    ir = np.minimum(np.floor(query[:, 1] / hr).astype(int), nr - 1)
    a = iz * (nr + 1) + ir
    tz, tr = query[:, 0] / hz - iz, query[:, 1] / hr - ir
    shape = np.column_stack(((1 - tz) * (1 - tr), (1 - tz) * tr, tz * tr, tz * (1 - tr)))
    cell = np.column_stack((a, a + 1, a + nr + 2, a + nr + 1))
    if not np.array_equal(cell, ids[iz * nr + ir][:, (0, 3, 2, 1)]):
        raise AssertionError(f"reference element ordering changed in {path.name}")
    u = np.einsum("pa,tpad->tpd", shape, disp[:, cell, :])
    vv = np.einsum("pa,tpad->tpd", shape, vel[:, cell, :])
    return times, u, vv


def rms_t(a, wts):
    """Volume-weighted RMS over particles for each sample time; a has shape (t, p, 2)."""
    return np.sqrt(np.einsum("p,tpd->t", wts, a * a) / np.sum(wts))


def main(run_id):
    out = tc.HERE / "runs" / "q4_ref_check" / run_id
    out.mkdir(parents=True, exist_ok=False)
    hist, summ = {}, {"files": {str(k): str(v) for k, v in FILES.items()}, "per_h": {}, "mpm_final": {}}
    for h in (0.0125, 0.003125):
        st = tc.initial_state(h)
        q = np.column_stack((st["x"][:, 0] - tc.X0, st["x"][:, 1]))
        V0 = st["V0"]
        t16, u16, v16 = reference_from(FILES[16], q)
        t32, u32, v32 = reference_from(FILES[32], q)
        if not np.array_equal(t16, t32):
            raise AssertionError("sample times differ between n16 and n32")
        # implementation check against td_cylinder.reference (n32)
        _, u_tc, v_tc = tc.reference(q)
        same = bool(np.array_equal(u_tc, u32) and np.array_equal(v_tc, v32))
        du, dv = rms_t(u16 - u32, V0), rms_t(v16 - v32, V0)
        nu, nv = rms_t(u32, V0), rms_t(v32, V0)
        tag = f"h{h:g}"
        hist[f"{tag}_du"], hist[f"{tag}_dv"], hist[f"{tag}_u_rms"], hist[f"{tag}_v_rms"] = du, dv, nu, nv
        hist["times_s"] = t32
        i_end = len(t32) - 1
        summ["per_h"][tag] = dict(
            n_particles=len(V0), matches_td_cylinder_reference=same,
            dv_final=float(dv[i_end]), dv_max=float(dv.max()), t_dv_max=float(t32[np.argmax(dv)]),
            v_rms_final=float(nv[i_end]), v_rms_mean=float(nv.mean()),
            dv_rel_final=float(dv[i_end] / nv[i_end]),
            du_final=float(du[i_end]), du_max=float(du.max()),
            u_rms_final=float(nu[i_end]), u_rms_max=float(nu.max()),
            e32_v_final_richardson=float(dv[i_end] / 3.0), e32_v_max_richardson=float(dv.max() / 3.0))
        vR = (4.0 * v32 - v16) / 3.0
        for d in sorted((tc.HERE / "runs" / "td_cylinder" / "r2").glob(f"h{h:g}_dt*")):
            if d.name.endswith("_affine"):
                continue
            s = json.loads((d / "summary.json").read_text())
            with np.load(d / "final_state.npz") as f:
                v = np.asarray(f["v"])
            e = {}
            for name, ref in (("n16", v16), ("n32", v32), ("richardson", vR)):
                e[name] = tc.werr(v, tc.interp_ref(t32, ref, s["steps"] * s["dt"]), V0)
            e["r2_v_error_final"] = s["v_error_final"]
            e["n32_vs_r2_rel"] = abs(e["n32"] - s["v_error_final"]) / s["v_error_final"]
            e["dt"] = s["dt"]
            summ["mpm_final"][d.name] = e
    np.savez(out / "history.npz", **hist)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    main(ap.parse_args().run_id)
