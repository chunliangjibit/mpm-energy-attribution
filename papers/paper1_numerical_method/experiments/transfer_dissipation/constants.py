"""Exact one-step transfer gain of the B-spline particle-grid round trip.

Units h = 1. Gain g(k) = sum_i A_i exp(i k i), with A_i the node-to-node kernel.
PIC:  A_i = S_i / m0
APIC: A_i = (S_i + 4 Q_i) / m0,  Q_i = sum N(x) N(x-i) (i-x) (-x)
where the sums are over one period of particles (discrete) or an integral (continuum),
and m0 is the grid mass. D = 1/4 (quadratic) or 1/3 (cubic).
"""
import sympy as sp

x = sp.symbols("x")


def quad_pieces(t):
    return [(-sp.Rational(3, 2), -sp.Rational(1, 2), sp.Rational(1, 2) * (sp.Rational(3, 2) + t) ** 2),
            (-sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(3, 4) - t ** 2),
            (sp.Rational(1, 2), sp.Rational(3, 2), sp.Rational(1, 2) * (sp.Rational(3, 2) - t) ** 2)]


def cubic_pieces(t):
    a = sp.Abs(t)
    return [(-2, -1, (2 + t) ** 3 / 6),
            (-1, 1, sp.Rational(2, 3) - t ** 2 + sp.Abs(t) ** 3 / 2),
            (1, 2, (2 - t) ** 3 / 6)]


def quad_val(t):
    a = sp.Abs(t)
    if a < sp.Rational(1, 2):
        return sp.Rational(3, 4) - t ** 2
    if a < sp.Rational(3, 2):
        return sp.Rational(1, 2) * (sp.Rational(3, 2) - a) ** 2
    return sp.Integer(0)


def cubic_val(t):
    a = sp.Abs(t)
    if a < 1:
        return sp.Rational(2, 3) - t ** 2 + a ** 3 / 2
    if a < 2:
        return (2 - a) ** 3 / 6
    return sp.Integer(0)


def continuum_kernel(pieces, apic, D, span):
    A = {}
    for i in range(-span, span + 1):
        tot = 0
        for lo, hi, p in pieces(x):
            for lo2, hi2, q in pieces(x - i):
                a = max(lo, lo2 + i)
                b = min(hi, hi2 + i)
                if a < b:
                    fac = 1 + (i - x) * (-x) / D if apic else 1
                    tot += sp.integrate(p * q * fac, (x, a, b))
        A[i] = sp.simplify(sp.expand(tot))
    return A


def discrete_kernel(val, apic, D, ppc, offset, span):
    xs = [sp.Rational(j, ppc) + sp.Rational(offset, ppc) for j in range(-span * ppc, span * ppc)]
    m0 = sum(val(xp) for xp in xs) / ppc
    A = {}
    for i in range(-span, span + 1):
        s = sum(val(xp) * val(xp - i) * ((1 + (i - xp) * (-xp) / D) if apic else 1) for xp in xs)
        A[i] = sp.simplify(sp.together(s / ppc / m0))
    return A


def gain_series(A, order=8):
    k = sp.symbols("k", real=True)
    g = sum(A[i] * sp.cos(k * i) for i in A)
    g = sp.expand(sp.trigsimp(sp.expand(g)))
    return sp.expand(sp.series(1 - g, k, 0, order).removeO()), g


import pathlib
if __name__ == "__main__":
    jobs = [("quad continuum APIC", continuum_kernel(quad_pieces, True, sp.Rational(1, 4), 2)),
            ("quad continuum PIC", continuum_kernel(quad_pieces, False, sp.Rational(1, 4), 2)),
            ("cubic continuum APIC", continuum_kernel(cubic_pieces, True, sp.Rational(1, 3), 3)),
            ("cubic continuum PIC", continuum_kernel(cubic_pieces, False, sp.Rational(1, 3), 3))]
    for ppc in (1, 2, 3, 4):
        for o in (0, sp.Rational(1, 10), sp.Rational(1, 4), sp.Rational(1, 2)):
            jobs.append((f"quad ppc={ppc} o={o} APIC",
                         discrete_kernel(quad_val, True, sp.Rational(1, 4), ppc, o, 2)))
    for o in (0, sp.Rational(1, 2)):
        jobs.append((f"quad ppc=2 o={o} PIC",
                     discrete_kernel(quad_val, False, sp.Rational(1, 4), 2, o, 2)))
    for ppc in (1, 2):
        for o in (0, sp.Rational(1, 2)):
            jobs.append((f"cubic ppc={ppc} o={o} APIC",
                         discrete_kernel(cubic_val, True, sp.Rational(1, 3), ppc, o, 3)))
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    out = pathlib.Path(__file__).parent / "runs" / "constants" / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for label, A in jobs:
        s, g = gain_series(A)
        k = sp.symbols("k", real=True)
        g0 = sp.simplify(g.subs(k, 0))
        rows.append(dict(label=label, one_minus_g=str(s), g0=str(g0), kernel={str(i): str(v) for i, v in A.items()}))
        print(label, "| 1-g =", s, "| g(0) =", g0)
    (out / "summary.json").write_text(json.dumps({"termination": "completed", "rows": rows}, indent=1))
    (out / "config.json").write_text(json.dumps({"jobs": [j[0] for j in jobs]}, indent=1))
