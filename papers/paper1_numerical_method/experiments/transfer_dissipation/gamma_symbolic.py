"""Symbolic steps behind gamma_series.py (sympy, no numerics).

1. Reduced 2x2 model: the cross coefficient from the eigenvector decomposition equals
   the closed form used in gamma_series.reduced_gamma.
2. Expansion of that closed form in q, eps (Taylor, total order <= 2) and theta
   (Laurent): the terms used in gamma_series.series_gamma, and the leading omitted terms.
3. Quadratic B-spline stencil moments and the kappa expansion of |c_v|^2, |c_e|^2, Y_p.
"""
import json
import pathlib

import sympy as sp


def reduced_model():
    g, dt, K, p, Y = sp.symbols("g dt K p Y", positive=True)
    lp, lm = sp.symbols("lp lm")
    vec = lambda l: sp.Matrix([dt * K, g - l])          # eigenvector of [[g,-dt K],[dt g,1-dt^2 K]]
    A, B = sp.symbols("A B")
    sol = sp.solve(list(A * vec(lp) + B * vec(lm) - sp.Matrix([Y, dt * Y])), [A, B])
    cp, cm = sol[A] / lp, sol[B] / lm                   # coefficients of s0 (one step back)
    swap = {lp: lm, lm: lp}
    conj = lambda x: x.xreplace(swap)                   # real matrix, oscillatory pair: conj(lp) = lm
    vi, vj = vec(lp), vec(lm)
    gam = conj(cp) * cm * (p * conj(vi[0]) * vj[0] + K * conj(vi[1]) * vj[1])   # E0 = 1/4 cancels
    closed = Y ** 2 * (1 - lm) * (p * (1 - lm) / lm ** 2 + (1 - lp)) / (lp - lm) ** 2
    diff = sp.simplify((gam - closed).subs(K, (g + 1 - lp - lm) / dt ** 2).subs(g, lp * lm))
    return {"closed_form": str(closed), "diff": str(diff), "ok": diff == 0}


def series():
    th, q, eps = sp.symbols("theta q epsilon", positive=True)
    s = sp.sqrt(1 - eps)
    lp, lm = s * sp.exp(sp.I * th), s * sp.exp(-sp.I * th)
    gam = (1 - lm) * ((1 - eps - q) * (1 - lm) / lm ** 2 + (1 - lp)) / (lp - lm) ** 2
    used = {  # (a, b): coefficient of q^a eps^b, truncated Laurent series in theta, as in series_gamma
        (0, 0): -th ** 2 / 8 + sp.I * th / 4,
        (1, 0): sp.Rational(-1, 4) - sp.I * th / 4,
        (0, 1): sp.Rational(1, 4) - sp.I / (4 * th) + sp.I * 5 * th / 24,
        (0, 2): -1 / (8 * th ** 2) - sp.I * 5 / (16 * th),
        (1, 1): sp.Rational(-5, 8) + sp.I / (4 * th),
        (2, 0): sp.Integer(0),
    }
    out, ok = {}, True
    for (a, b), c_used in used.items():
        c = sp.diff(gam, q, a, eps, b).subs({q: 0, eps: 0}) / (sp.factorial(a) * sp.factorial(b))
        c = sp.simplify(c)
        ser = sp.expand(sp.series(c, th, 0, 3).removeO())
        rest = sp.expand(ser - c_used)
        rest_terms = sp.Add.make_args(rest) if rest != 0 else ()
        rest_orders = [int(sp.degree(sp.expand(t * th ** 4), th)) - 4 for t in rest_terms]
        # Orders kept by series_gamma, per coefficient: (0,0) through theta^2, (1,0) through theta^1,
        # (0,1) through theta^1, (0,2) through theta^-2, (1,1) through theta^-1; q^2 vanishes.
        need = {(0, 0): 3, (1, 0): 2, (0, 1): 2, (0, 2): 0, (1, 1): 1, (2, 0): -99}[(a, b)]
        good = all(o >= need for o in rest_orders)
        ok &= good
        out[f"q^{a} eps^{b}"] = {"series": str(ser), "omitted": str(rest),
                                 "omitted_min_theta_order": min(rest_orders) if rest_orders else None,
                                 "required_min": need, "ok": bool(good)}
    return {"terms": out, "ok": bool(ok)}


def stencil():
    t, k = sp.symbols("t kappa", real=True)
    h = sp.Rational(1, 2)
    w = [h * (3 * h - t) ** 2, 3 * h / 2 - (t - 1) ** 2, h * (t - h) ** 2]
    dw = [t - 3 * h, -2 * (t - 1), t - h]
    d = [j - t for j in range(3)]
    mom = {f"M{r}": str(sp.factor(sp.expand(sum(a * b ** r for a, b in zip(w, d))))) for r in range(5)}
    cv = sum(a * sp.exp(sp.I * k * b) for a, b in zip(w, d))
    ce = sum(a * sp.exp(sp.I * k * b) for a, b in zip(dw, d))
    Yp = sum(a * sp.exp(-sp.I * k * b) * (1 + sp.I * k * b) for a, b in zip(w, d))
    cv2 = sp.expand(sp.series(cv * sp.conjugate(cv), k, 0, 6).removeO())
    ce2 = sp.expand(sp.series(ce * sp.conjugate(ce), k, 0, 7).removeO())
    Ys = sp.expand(sp.series(Yp, k, 0, 4).removeO())
    lead_ok = (sp.simplify(cv2.coeff(k, 0) - 1) == 0 and sp.simplify(cv2.coeff(k, 2) + sp.Rational(1, 4)) == 0
               and ce2.coeff(k, 0) == 0 and sp.simplify(ce2.coeff(k, 2) - 1) == 0
               and sp.simplify(Ys.coeff(k, 0) - 1) == 0 and sp.simplify(Ys.coeff(k, 1)) == 0
               and sp.simplify(Ys.coeff(k, 2) - sp.Rational(1, 8)) == 0)
    return {"moments": mom,
            "cv2": str(sp.collect(cv2, k)), "ce2": str(sp.collect(ce2, k)), "Y_p": str(sp.collect(Ys, k)),
            "leading_independent_of_t": bool(lead_ok)}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    out = pathlib.Path(__file__).parent / "runs" / "gamma_symbolic" / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    res = {"reduced_model": reduced_model(), "series": series(), "stencil": stencil()}
    res["passed"] = bool(res["reduced_model"]["ok"] and res["series"]["ok"]
                         and res["stencil"]["leading_independent_of_t"])
    (out / "summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))
