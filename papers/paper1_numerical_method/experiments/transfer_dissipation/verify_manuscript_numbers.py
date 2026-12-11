"""Verify every number quoted in latex_v2/manuscript.tex against the archived runs.

Read-only. Prints PASS/FAIL per item. No simulation.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
CYL = RUNS / "td_cylinder" / "r2"
HS = (0.025, 0.0125, 0.00625, 0.003125)
DTS = (5e-6, 2.5e-6, 1.25e-6, 6.25e-7)

fails = []


def check(name, got, want, rtol=1e-3, atol=0.0):
    ok = abs(got - want) <= max(atol, rtol * abs(want))
    print(f"{'PASS' if ok else 'FAIL'}  {name:58s} got={got!r} want={want!r}")
    if not ok:
        fails.append(name)


def cyl(h, dt, affine=False):
    d = CYL / (f"h{h:g}_dt{dt:g}" + ("_affine" if affine else ""))
    return json.loads((d / "summary.json").read_text()), np.load(d / "history.npz")


print("=" * 100)
print("A. Table 3: E_rel and sum(L_s+L_f)/E0 at t=2.25 ms")
print("=" * 100)
quoted = {
    0.003125: [(-0.0222, 0.0131), (-0.0282, 0.0221), (-0.0420, 0.0376), (-0.0665, 0.0630)],
    0.00625: [(-0.1199, 0.1067), (-0.1706, 0.1613), (-0.2381, 0.2314), (-0.3187, 0.3137)],
    0.0125: [(-0.4169, 0.4018), (-0.4943, 0.4823), (-0.5589, 0.5498), (-0.6184, 0.6117)],
    0.025: [(-0.6989, 0.6757), (-0.7533, 0.7349), (-0.7934, 0.7771), (-0.7817, 0.7669)],
}
for h in HS:
    for i, dt in enumerate(DTS):
        s, _ = cyl(h, dt)
        c = s["cum_over_E0"]
        check(f"T3 E_rel h={h} dt={dt*1e6:g}us", round(s["E_rel_final"], 4), quoted[h][i][0], atol=6e-5)
        check(f"T3 trsf h={h} dt={dt*1e6:g}us", round(c["L_s"] + c["L_f"], 4), quoted[h][i][1], atol=6e-5)

print()
print("=" * 100)
print("B. Section 7.2 budget: h=0.0125, dt=2.5us, E0, sums, percentages")
print("=" * 100)
s, hist = cyl(0.0125, 2.5e-6)
check("E0 (J)", s["E0"], 2.0574761e-4, rtol=1e-7)
sum_Ls = hist["L_s"][1:].sum() / s["E0"]
sum_Lf = hist["L_f"][1:].sum() / s["E0"]
sum_Lay = hist["L_axis_y"][1:].sum() / s["E0"]
sum_dKa = hist["dK_a"][1:].sum() / s["E0"]
sum_Roff = (hist["R_WU"][1:] - hist["W_axis"][1:]).sum() / s["E0"]
sum_Wax = hist["W_axis"][1:].sum() / s["E0"]
sum_W = hist["W"][1:].sum() / s["E0"]
check("sum L_s / E0", round(sum_Ls, 4), 0.2518)
check("sum L_f / E0", round(sum_Lf, 4), 0.2305)
check("sum L_axis_y / E0", round(sum_Lay, 6), 6.13e-4, rtol=2e-2)
check("Delta K_a / E0", round(sum_dKa, 5), 0.00537, rtol=2e-3)
check("sum R_off / E0", round(sum_Roff, 5), -0.00597, rtol=3e-3)
check("sum L_axis / E0 (=W+L_ay)", round(sum_Wax + sum_Lay, 5), 0.01665, rtol=2e-3)
check("sum W_axis / E0", round(sum_Wax, 5), 0.01603, rtol=2e-3)
check("sum W / E0", round(sum_W, 4), -0.1925, rtol=2e-3)
check("identity: -Ls-Lf-Lay-dKa+Roff = E_rel",
      -(sum_Ls + sum_Lf + sum_Lay) - sum_dKa + sum_Roff, s["E_rel_final"], atol=2e-4)
check("scatter+gather share of loss", (sum_Ls + sum_Lf) / abs(s["E_rel_final"]), 0.98, rtol=2e-2)
check("n steps", len(hist["time_s"]) - 1, 900)
npart = len(np.load(CYL / "h0.0125_dt2.5e-06" / "final_state.npz")["x"])
check("n particles", npart, 512)

print()
print("=" * 100)
print("C. Section 7.4: growth factors on halving dt, excluding first step")
print("=" * 100)


def cum_excl_first(h, dt):
    _, hh = cyl(h, dt)
    E0 = json.loads((CYL / f"h{h:g}_dt{dt:g}" / "summary.json").read_text())["E0"]
    return (hh["L_s"][2:] + hh["L_f"][2:]).sum() / E0


for h, want in ((0.003125, (1.79, 1.77, 1.71)), (0.00625, (1.55, 1.46, 1.37))):
    vals = [cum_excl_first(h, dt) for dt in DTS]
    got = tuple(round(vals[i + 1] / vals[i], 2) for i in range(3))
    for i, (g, w) in enumerate(zip(got, want)):
        check(f"growth factor h={h} step {i+1}", g, w, atol=0.02)
    print(f"      quoted tuple was {want}, recomputed {got}")

print()
print("=" * 100)
print("D. Section 7.4: per-step L/K medians in the last fifth")
print("=" * 100)
for h, dt, want in ((0.003125, 5e-6, 8.8e-5), (0.003125, 6.25e-7, 5.7e-5)):
    _, hh = cyl(h, dt)
    n = len(hh["time_s"]) - 1
    lo = 1 + int(0.8 * n)
    r = (hh["L_s"][lo:] + hh["L_f"][lo:]) / hh["K"][lo - 1:-1]
    check(f"median L/K last fifth h={h} dt={dt*1e6:g}", float(np.median(r)), want, rtol=3e-2)
for h, dt, want in ((0.003125, 5e-6, 6.3e-6), (0.0125, 5e-6, None)):
    _, hh = cyl(h, dt)
    check(f"L/K at second step h={h} dt={dt*1e6:g}",
          float((hh['L_s'][2] + hh['L_f'][2]) / hh['K'][1]), want, rtol=5e-2) if want else None

print()
print("=" * 100)
print("E. Section 7.6: h order of the cumulative transfer loss")
print("=" * 100)
a = cyl(0.00625, 5e-6)[0]["cum_over_E0"]
b = cyl(0.003125, 5e-6)[0]["cum_over_E0"]
r1 = (a["L_s"] + a["L_f"]) / (b["L_s"] + b["L_f"])
a = cyl(0.00625, 6.25e-7)[0]["cum_over_E0"]
b = cyl(0.003125, 6.25e-7)[0]["cum_over_E0"]
r2 = (a["L_s"] + a["L_f"]) / (b["L_s"] + b["L_f"])
check("ratio 0.00625->0.003125 at dt=5us", round(r1, 1), 8.1, atol=0.1)
check("ratio 0.00625->0.003125 at dt=0.625us", round(r2, 1), 5.0, atol=0.1)
check("h order from ratio at 5us", np.log2(r1), 3.02, atol=0.05)
check("h order from ratio at 0.625us", np.log2(r2), 2.32, atol=0.05)

print()
print("=" * 100)
print("F. Section 7.3 start-up (C=0 vs analytic C)")
print("=" * 100)
for i, dt in enumerate(DTS):
    s0, h0 = cyl(0.0125, dt)
    s1, _ = cyl(0.0125, dt, affine=True)
    e0 = s0['E_rel_final']
    e1 = s1['E_rel_final']
    print(f"      dt={dt*1e6:>6g}us  C=0: L_s1={h0['L_s'][1]:.4f} "
          f"dKa1={h0['dK_a'][1]:.4f} E_rel={e0:+.4f} | analytic C: E_rel={e1:+.4f}")
    check(f"startup E_rel shift dt={dt*1e6:g}", round(s1["E_rel_final"] - s0["E_rel_final"], 3), (0.016, 0.010, 0.007, 0.004)[i], atol=0.004)

print()
print("=" * 100)
print("G. Section 7.7 restart-free checks: round trips")
print("=" * 100)
for h, want_lo, want_hi in ((0.003125, 0.65, 0.74), (0.00625, 0.39, 0.55)):
    for dt in DTS:
        r = json.loads((RUNS / "td_cylinder_roundtrip" / "r1" / f"h{h:g}_dt{dt:g}" / "result.json").read_text())
        ratio = np.array(r["cases"]["t2.25ms"]["ratio"])
        rel = ratio[-1] / ratio[0]
        ok = want_lo - 0.02 <= rel <= want_hi + 0.02
        print(f"{'PASS' if ok else 'FAIL'}  k=400/first h={h} dt={dt*1e6:g}us  {rel:.3f} "
              f"(want {want_lo}-{want_hi})")
        if not ok:
            fails.append(f"roundtrip {h} {dt}")

print()
print("=" * 100)
print("SUMMARY")
print("=" * 100)
print(f"{len(fails)} failing items" if fails else "all checked items pass")
for f in fails:
    print("  -", f)
