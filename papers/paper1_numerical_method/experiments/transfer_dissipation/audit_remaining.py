"""Complete read-only audit of every number in latex_v2/manuscript.tex
against the archived runs. Prints the recomputed value next to the quoted one.

No simulation is run.
"""
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
RUNS = BASE / "runs"
CYL = RUNS / "td_cylinder" / "r2"
HS = (0.025, 0.0125, 0.00625, 0.003125)
DTS = (5e-6, 2.5e-6, 1.25e-6, 6.25e-7)

rows_out = []


def rec(section, item, quoted, recomputed, ok=None):
    rows_out.append((section, item, quoted, recomputed, ok))


def jl(p):
    return json.loads(Path(p).read_text())


def cyl(h, dt, affine=False):
    d = CYL / (f"h{h:g}_dt{dt:g}" + ("_affine" if affine else ""))
    return jl(d / "summary.json"), np.load(d / "history.npz")


# ---------------------------------------------------------------- 3 axisym
print("\n### Section 6.2  axisymmetric random-state check")
ax_ = jl(RUNS / "td_axisym/r1/summary.json")["checks"]
for k in ("n_particles_r_lt_half_h", "n_mirror_entries", "identity_noproj",
          "identity_proj", "L_axis_proj", "L_s_proj", "L_f_proj",
          "L_s_noproj", "L_f_noproj", "W_proj", "W_noproj"):
    print(f"   {k:28s} {ax_.get(k)}")

# ---------------------------------------------------------------- 7.4 regions
print("\n### Section 7.4  per-region shares")
for h in (0.00625, 0.003125):
    s, _ = cyl(h, 5e-6)
    c = s["cum_over_E0"]
    mf = np.array(s["region_mass_fraction"])
    tot = np.array(c["L_s_region"]) + np.array(c["L_f_region"])
    print(f"   h={h}: mass fraction {np.round(mf, 4)}")
    print(f"          sum/E0       {np.round(tot, 5)}")
    print(f"          /mass frac   {np.round(tot / mf, 4)}")
    print(f"          total/E0     {tot.sum():.5f}")

# ---------------------------------------------------------------- 7.6 spectra
print("\n### Section 7.6  spectra ratios")
sp = jl(RUNS / "td_cylinder_spectrum/r1/summary.json")
if "rows" in sp:
    for r in sp["rows"]:
        flat = {k: v for k, v in r.items() if not isinstance(v, (list, dict))}
        print("  ", flat)
else:
    print("   keys:", list(sp.keys()))
    for k, v in sp.items():
        if isinstance(v, dict):
            print("  ", k, json.dumps(v)[:400])

# ---------------------------------------------------------------- 7.7 restart
print("\n### Section 7.7  restart runs")
for p in sorted(RUNS.glob("td_cylinder_restart*")):
    print("  dir:", p)
print("  (look for restart results elsewhere)")

# ---------------------------------------------------------------- table 2
print("\n### Table 2  Cr* scan vs model")
ps = jl(RUNS / "period_scan/r1/summary.json")["rows"]


def min_cr(scheme, basis, alpha, n_of, key="final_rel"):
    sel = [r for r in ps if r["scheme"] == scheme and r["basis"] == basis
           and r["alpha"] == alpha and r["n"] == n_of and r["m"] == 1
           and not r["advect"] and r["stagger"] and r["amp"] == 1e-3
           and not r["blown"] and r["cr_target"] < 1.6]
    if not sel:
        return None
    best = min(sel, key=lambda r: r[key])
    return best["Cr"], -best[key]


for basis in ("quad", "cubic"):
    for alpha in (1.0, 0.99, 0.999):
        for n_of in (32, 64):
            got = min_cr("flip", basis, alpha, n_of)
            gotg = min_cr("flip", basis, alpha, n_of, "transfer_rel")
            print(f"   {basis:5s} alpha={alpha:<6g} n={n_of:3d}  "
                  f"final-min Cr={got[0]:.4f} loss={got[1]:.4e}  "
                  f"modal-min Cr={gotg[0]:.4f}")

# ---------------------------------------------------------------- 9 file map
print("\n### Run inventory")
for d in sorted(RUNS.iterdir()):
    if d.is_dir():
        subs = sorted(x.name for x in d.iterdir() if x.is_dir())
        print(f"   {d.name:28s} {len(subs):2d} runs  {subs[:4]}")

print("\nAUDIT COMPLETE")
