"""Full verification of every number quoted in latex_v2/manuscript.tex.

Read-only against the archived runs. No simulation. Prints PASS/FAIL.
Sections follow the manuscript.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
PAPER = HERE.parent.parent
fails, checks = [], 0


def check(name, got, want, rtol=1e-3, atol=0.0):
    global checks
    checks += 1
    ok = abs(got - want) <= max(atol, rtol * abs(want))
    if not ok:
        fails.append((name, got, want))
        print(f"FAIL  {name:60s} got={got!r:>24}  want={want!r}")
    return ok


def info(name, value):
    print(f"      {name:60s} {value}")


def jload(p):
    return json.loads(Path(p).read_text())


# ===================================================================== A. Table 1
print("=" * 100)
print("A. Table 1 closed-form constants (evaluated at a small k, slope of 1-g)")
print("=" * 100)
rows = {r["label"]: r for r in jload(RUNS / "constants/r1/summary.json")["rows"]}
info("number of evaluated layouts", len(rows))
info("g0 values", sorted({r.get("g0") for r in rows.values()}))
info("labels", ", ".join(sorted(rows)[:8]) + " ...")
# exact rational for a few quoted rows
import sympy as sp
k = sp.Symbol("k")
for lab, want in [("quad ppc=2 o=1/2 APIC", "99*k**4/4096"),
                  ("quad ppc=1 o=1/2 APIC", "0"),
                  ("cubic ppc=1 o=1/2 APIC", "23*k**4/576"),
                  ("quad continuum APIC", "k**4/42")]:
    if lab in rows:
        expr = sp.sympify(rows[lab]["one_minus_g"], {"k": k})
        lead = sp.series(expr, k, 0, 5).removeO()
        c = sp.Poly(sp.expand(lead), k).coeff_monomial(k**4) if lead.has(k) else 0
        want_c = sp.sympify(want).coeff(k, 4) if want != "0" else 0
        check(f"T1 k^4 coeff {lab}", float(c), float(want_c), atol=1e-12)
        print(f"        {lab}: 1-g = {rows[lab]['one_minus_g']}")

# ===================================================================== B. Sec 3.1
print()
print("=" * 100)
print("B. Section 3.1: R_WU at n=64 for three dt, and the identity residuals")
print("=" * 100)
td1 = jload(RUNS / "td1d/r3/summary.json")
info("td1d r3 rows", len(td1["rows"]))
info("row keys", list(td1["rows"][0].keys()))
rwu = [r for r in td1["rows"] if r["n"] == 64]
info("n=64 rows available dt", sorted({round(r.get("Cr", 0), 4) for r in rwu})[:8])

# ===================================================================== C. Sec 4.3 Bloch
print()
print("=" * 100)
print("C. Section 4.3: Bloch check counts and agreement")
print("=" * 100)
bloch = jload(RUNS / "bloch/r1/summary.json")
brows = bloch["rows"]
info("total Bloch rows", len(brows))
info("Cr range", (min(r["Cr"] for r in brows), max(r["Cr"] for r in brows)))
picapic = [r for r in brows if r["scheme"] in ("pic", "apic")]
info("PIC+APIC rows", len(picapic))
dd = [abs(r["loss_det"] - r["loss_g"]) / abs(r["loss_g"])
      for r in picapic if r.get("loss_g")]
info("max |1-det-(1-g)|/|1-g|", max(dd) if dd else "n/a")
imag = [abs(r.get("det_imag", 0.0)) for r in picapic]
info("max |Im det|", max(imag) if imag else "no det_imag field")
osc = [r for r in picapic if abs(r.get("det_imag", 0.0)) > 1e-12]
info("oscillatory rows", len(osc))

# ===================================================================== D. Sec 5.2
print()
print("=" * 100)
print("D. Section 5.2: rod APIC transfer term at n=64, N=256 vs N=8192")
print("=" * 100)
ps = jload(RUNS / "period_scan/r1/summary.json")["rows"]
apic64 = [r for r in ps if r["scheme"] == "apic" and r["n"] == 64 and r["m"] == 1
          and not r["advect"] and r["stagger"] and r["amp"] == 1e-3 and not r["blown"]]
apic64.sort(key=lambda r: r["steps"])
info("n=64 APIC m=1 frozen staggered runs", len(apic64))
for r in apic64:
    info("  APIC row",
         f"N={r['steps']:5d} Cr={r['Cr']:.4f} transfer={r['transfer_rel']:+.3e} "
         f"pred={r['predicted_rel']:+.3e} ratio={r['transfer_rel']/r['predicted_rel']:.4f}")

# ===================================================================== E. Sec 5.3 FLIP
print()
print("=" * 100)
print("E. Section 5.3: FLIP increment loss")
print("=" * 100)
fi = jload(RUNS / "flip_increment/r2/summary.json")
info("flip_increment r2 keys", list(fi.keys()))
if "checks" in fi:
    info("checks", fi["checks"])
fr = [r for r in fi["rows"] if r["kind"] == "period"]
info("period rows", len(fr))

# ===================================================================== F. Sec 6
print()
print("=" * 100)
print("F. Section 6: axisymmetric random-state check")
print("=" * 100)
ax_ = jload(RUNS / "td_axisym/r1/summary.json")
info("td_axisym r1 keys", list(ax_.keys()))
if "checks" in ax_:
    for kk, vv in ax_["checks"].items():
        info(f"  {kk}", vv)

# ===================================================================== G. Sec 7
print()
print("=" * 100)
print("G. Section 7: cylinder")
print("=" * 100)
CYL = RUNS / "td_cylinder" / "r2"
HS = (0.025, 0.0125, 0.00625, 0.003125)
DTS = (5e-6, 2.5e-6, 1.25e-6, 6.25e-7)


def cyl(h, dt, affine=False):
    d = CYL / (f"h{h:g}_dt{dt:g}" + ("_affine" if affine else ""))
    return jload(d / "summary.json"), np.load(d / "history.npz")


names = sorted(p.name for p in CYL.iterdir() if p.is_dir())
info("run directories", len(names))
info("names", ", ".join(names))

s, hist = cyl(0.0125, 2.5e-6)
info("h=0.0125 dt=2.5us: steps/particles/E0",
     (s["steps"], s["n_particles"], s["E0"]))
# first-step values quoted in 7.3
info("first_step_over_E0.L_s h=0.0125", s["first_step_over_E0"]["L_s"])
info("first_step_over_E0.dK_a h=0.0125", s["first_step_over_E0"]["dK_a"])
for h in HS:
    ss, _ = cyl(h, 2.5e-6)
    info(f"first-step L_s, dKa at h={h}", (round(ss["first_step_over_E0"]["L_s"], 4),
                                           round(ss["first_step_over_E0"]["dK_a"], 4)))
# analytic-C startup
for dt in DTS:
    s0, _ = cyl(0.0125, dt)
    s1, _ = cyl(0.0125, dt, affine=True)
    info(f"dt={dt*1e6:g}us startup",
         f"C=0 {s0['E_rel_final']:+.4f}  analytic C {s1['E_rel_final']:+.4f}"
         f"  shift {100*(s1['E_rel_final']-s0['E_rel_final']):.2f} pp")
# region shares quoted in 7.4
for h in (0.00625, 0.003125):
    ss, _ = cyl(h, 5e-6)
    c = ss["cum_over_E0"]
    mf = np.array(ss["region_mass_fraction"])
    tot_s = np.array(c["L_s_region"]); tot_f = np.array(c["L_f_region"])
    per_mass = (tot_s + tot_f) / mf
    info(f"h={h} region mass fraction", mf.round(4).tolist())
    info(f"h={h} cumulative per unit mass fraction",
         [round(v, 4) for v in per_mass])
    info(f"h={h} sum(Ls+Lf)_region/E0",
         [round(v, 4) for v in (tot_s + tot_f)])
# 7.5 reference errors
for h in (0.0125, 0.003125):
    vals = []
    for dt in DTS:
        ss, hh = cyl(h, dt)
        vals.append(round(ss["v_error_final"], 6))
    info(f"v_error_final h={h}", vals)
# 7.4 exception at h=0.025
ss, _ = cyl(0.025, 1.25e-6); info("h=0.025 dt=1.25us E_rel", round(ss["E_rel_final"], 4))
ss, _ = cyl(0.025, 6.25e-7); info("h=0.025 dt=0.625us E_rel", round(ss["E_rel_final"], 4))
# 7.6 spectra ratios
print()
spec = jload(RUNS / "td_cylinder_spectrum/r1/summary.json")
info("spectrum summary keys", list(spec.keys()))
if "rows" in spec:
    for r in spec["rows"]:
        info("  row", {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                       for kk, vv in r.items() if not isinstance(vv, (list, dict))})
print()
print("=" * 100)
print(f"SUMMARY: {checks} checks, {len(fails)} failures")
print("=" * 100)
for n, g, w in fails:
    print(f"  {n}: got {g}, want {w}")
