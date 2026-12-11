#!/usr/bin/env python3
"""Figures 13 and 14: Taylor-impact geometry and energy attribution.

Reads the production runs under experiments/taylor_impact/runs_v5_variational and
writes latex/figures/fig_taylor_geometry.pdf and fig_taylor_energy.pdf, with
the PNG copies used by the Chinese review build in latex/build/.

Figure 13  (a) final outlines against the Johnson-Holmquist experiment,
           (b) equivalent plastic strain of the baseline APIC run,
           (c) grid convergence of the three feature sizes,
           (d) axial profile of the peak equivalent plastic strain.
Figure 14  (a) five energy channels of the baseline run,
           (b) transfer dissipation for APIC (three grids) and PIC,
           (c) plastic work for APIC, PIC and the projection wall,
           (d) time-step sensitivity of transfer loss and work-storage defect.
"""
import csv
import json
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.lines import Line2D

HERE = pathlib.Path(__file__).resolve().parent
PAPER = HERE.parents[1]
LATEX = PAPER / "latex"
RUNS = HERE / "runs_v5_variational"

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9"]
GREY = "#555555"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.labelsize": 8.5, "axes.titlesize": 8.5, "axes.titleweight": "semibold",
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .7, "axes.edgecolor": "#33383D",
    "axes.axisbelow": True, "grid.color": "#DDE2E8", "grid.linewidth": .5,
    "lines.linewidth": 1.5, "lines.markersize": 5,
    "lines.markerfacecolor": "white", "lines.markeredgewidth": 1.1,
    "xtick.major.width": .7, "ytick.major.width": .7,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.frameon": False, "legend.handlelength": 1.6,
    "legend.columnspacing": 1.1, "legend.handletextpad": .5,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.prop_cycle": cycler(color=OKABE_ITO),
})

BASE = "h0.20_apic_penalty_cfl0.10"
COARSE = "h0.40_apic_penalty_cfl0.10"
FINE = "h0.10_apic_penalty_cfl0.10"
PIC = "h0.20_pic_penalty_cfl0.10"
PROJ = "h0.20_apic_projection_cfl0.10"
STEEL = "h0.20_steel_apic_penalty_cfl0.10"
DT = "h0.20_apic_penalty_cfl0.05"
FLIP099 = "h0.20_flip099_penalty_cfl0.10"
FLIP100 = "h0.20_flip100_penalty_cfl0.10"
FLIP095 = "h0.20_flip095_penalty_cfl0.10"

EXP = dict(length=16.2, diameter=13.5, bulge=10.1, bulge_station=0.2 * 25.4)


def have(name):
    return (RUNS / name / "summary.json").exists()


def summary(name):
    return json.loads((RUNS / name / "summary.json").read_text())


def load_history(name):
    with open(RUNS / name / "history.csv") as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def load_profile(name):
    """Outer radius from a sliding axial band: immune to warped particle rows."""
    f = np.load(RUNS / name / "fields_final.npz")
    z, r = f["x"][:, 0], f["x"][:, 1]
    zg = np.linspace(0.0, float(z.max()), 241)
    half = 1.2e-4
    rr = np.empty_like(zg)
    for k, z0 in enumerate(zg):
        sel = np.abs(z - z0) < half
        rr[k] = r[sel].max() if np.any(sel) else np.nan
    keep = np.isfinite(rr) & (rr > 0)
    return zg[keep] * 1e3, rr[keep] * 1e3


def exp_markers(ax, color="#111111"):
    """Measured D and W markers; the legend handles are built separately."""
    ax.plot([0.0], [EXP["diameter"] / 2], marker="v", ms=6.0, mfc="white",
            mec=color, mew=1.1, ls="none", zorder=6)
    ax.plot([EXP["bulge_station"]], [EXP["bulge"] / 2], marker="D", ms=5.2,
            mfc="white", mec=color, mew=1.1, ls="none", zorder=6)
    ax.plot([EXP["length"], EXP["length"]], [0.0, 4.9], color=color, lw=0.9,
            ls=(0, (2.2, 1.8)), zorder=4)


def figure_geometry():
    c = summary(BASE)
    cfg = json.loads((RUNS / BASE / "config.json").read_text())
    fields = np.load(RUNS / BASE / "fields_final.npz")
    fig = plt.figure(figsize=(156 / 25.4, 5.05), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=(1.08, 1.85), hspace=0.06,
                          wspace=0.10)

    # (a) outlines
    ax = fig.add_subplot(gs[0, 0])
    L0, R0 = cfg["length"] * 1e3, cfg["radius"] * 1e3
    ax.plot([0, L0, L0, 0, 0], [0, 0, R0, R0, 0], color="#999999",
            lw=0.9, ls="--", label="initial")
    z0, r0 = load_profile(BASE)
    ax.plot(z0, r0, color=OKABE_ITO[0], lw=1.7, label="APIC")
    if have(PIC):
        zp, rp = load_profile(PIC)
        ax.plot(zp, rp, color=OKABE_ITO[1], lw=1.4, ls=(0, (4.5, 1.6)),
                label="PIC")
    if have(STEEL):
        zs, rs = load_profile(STEEL)
        ax.plot(zs, rs, color=OKABE_ITO[2], lw=1.3, label="steel, APIC")
    if have(FLIP095):
        zf, rf = load_profile(FLIP095)
        ax.plot(zf, rf, color=OKABE_ITO[3], lw=1.3, ls=(0, (1.6, 1.3)),
                label="FLIP-0.95")
    exp_markers(ax)
    ax.axvline(0.0, color="#33383D", lw=1.0, zorder=3)
    ax.axvline(EXP["bulge_station"], color=GREY, lw=0.7, ls=(0, (1.2, 1.6)),
               zorder=3)
    ax.annotate("wall", (0.45, 1.35), fontsize=7.4, color="#33383D",
                ha="left", va="center")
    ax.annotate(r"$0.2L_0$", (EXP["bulge_station"] + 0.30, 2.75), fontsize=7.4,
                color=GREY, ha="left", va="center")
    ax.annotate(r"$L_0$", (L0 - 0.35, 0.42), fontsize=7.4, color="#777777",
                ha="right", va="bottom")
    ax.set_xlabel("$z$ (mm)", labelpad=1)
    ax.set_ylabel("$r$ (mm)", labelpad=1)
    ax.set_title("(a) final outline", loc="left", pad=3)
    ax.set_xlim(-0.8, 26.2)
    ax.set_ylim(0, 9.2)
    ax.set_box_aspect(9.2 / 27.0)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_yticks([0, 2, 4, 6, 8])
    handles, labels = ax.get_legend_handles_labels()
    # measured markers: the glyph in the label carries the shape, the handle
    # itself is left empty so that no oversized symbol repeats beside it
    handles += [
        Line2D([], [], ls="none", label=r"$\triangledown$ $D$ (exp.)"),
        Line2D([], [], ls="none", label=r"$\diamond$ $W$ (exp.)"),
    ]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.01, 1.03),
              ncol=2, fontsize=7.0, handlelength=1.1, labelspacing=0.18,
              columnspacing=0.65, handletextpad=0.35,
              borderpad=0.1, borderaxespad=0.0, frameon=False)

    # (b) equivalent plastic strain, particles only: no air triangles
    ax = fig.add_subplot(gs[0, 1])
    x = fields["x"]
    ep = fields["ep"]
    order = np.argsort(ep)
    sc = ax.scatter(x[order, 0] * 1e3, x[order, 1] * 1e3, c=ep[order],
                    s=4.2, marker="o", linewidths=0, cmap="viridis",
                    rasterized=True)
    ax.plot(z0, r0, color="#222222", lw=0.5)
    ax.set_xlabel("$z$ (mm)", labelpad=1)
    ax.set_ylabel("$r$ (mm)", labelpad=1)
    ax.set_title(r"(b) plastic strain", loc="left", pad=3)
    ax.set_xlim(-0.8, 17.8)
    ax.set_ylim(0, 9.2)
    ax.set_box_aspect(9.2 / 18.6)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_yticks([0, 2, 4, 6, 8])
    cb = fig.colorbar(sc, ax=ax, pad=0.014, shrink=0.84, aspect=20)
    cb.set_label(r"$\bar\varepsilon_p$", fontsize=8.4, labelpad=4)
    cb.ax.tick_params(labelsize=7.6, length=2.2, width=0.6)
    cb.outline.set_linewidth(0.5)

    # (c) grid convergence of the feature sizes
    ax = fig.add_subplot(gs[1, 0])
    hs = [0.4, 0.2, 0.1]
    keys = ["length", "diameter", "bulge"]
    labels = ["$L$", "$D$", "$W$"]
    colors = [OKABE_ITO[0], OKABE_ITO[1], OKABE_ITO[2]]
    expv = [EXP["length"], EXP["diameter"], EXP["bulge"]]
    names = [COARSE, BASE, FINE]
    for k, lab, col, ev in zip(keys, labels, colors, expv):
        y = [summary(n)["final"][k] * 1e3 if have(n) else np.nan for n in names]
        ax.plot(hs, y, marker="o", color=col, label=lab)
        ax.axhline(ev, color=col, lw=0.8, ls=(0, (2.5, 2.0)))
    ax.set_xticks(hs)
    ax.set_xticklabels(["0.4", "0.2", "0.1"])
    ax.set_xlabel("$h$ (mm)", labelpad=1)
    ax.set_ylabel("feature size (mm)", labelpad=1)
    ax.set_title("(c) grid convergence", loc="left", pad=3)
    ax.set_xlim(0.46, 0.04)
    ax.set_ylim(7.8, 18.4)
    ax.legend(loc="lower left", ncol=3, fontsize=8.0, columnspacing=0.9,
              handlelength=1.3, labelspacing=0.2, borderaxespad=0.2)
    for n, xt in zip(names, hs):
        if have(n):
            ax.annotate(rf"$\bar\Delta$={100*summary(n)['mean_error']:.1f}%",
                        (xt, 17.35), ha="center", fontsize=7.6, color=GREY)

    # (d) axial profile of the peak equivalent plastic strain in each slice
    ax = fig.add_subplot(gs[1, 1])
    for n, lab, col in ((BASE, "APIC", OKABE_ITO[0]),
                        (PIC, "PIC", OKABE_ITO[1]),
                        (STEEL, "steel, APIC", OKABE_ITO[2])):
        if have(n):
            zc, ec = axial_peak_strain(np.load(RUNS / n / "fields_final.npz"))
            ax.plot(zc, ec, color=col, lw=1.3, label=lab)
    ax.set_xlabel("$z$ (mm)", labelpad=1)
    ax.set_ylabel(r"max $\bar\varepsilon_p$", labelpad=1)
    ax.set_title("(d) axial peak plastic strain", loc="left", pad=3)
    ax.set_xlim(-0.8, 26.2)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_ylim(0, 2.42)
    ax.legend(loc="upper right", fontsize=8.0, handlelength=1.5)

    return fig


def axial_peak_strain(fields, nbins=72):
    """Peak equivalent plastic strain in each axial slice.

    For every reconstruction station z0 the panel reports
    max(ep) over all particles with |z - z0| < 1.2e-4, i.e. the
    through-section maximum of the equivalent plastic strain, not a
    surface value.
    """
    z = fields["x"][:, 0]
    ep = fields["ep"]
    zg = np.linspace(0.0, float(z.max()), nbins)
    half = 1.2e-4
    out = np.empty_like(zg)
    for k, z0 in enumerate(zg):
        sel = np.abs(z - z0) < half
        out[k] = ep[sel].max() if np.any(sel) else np.nan
    return zg * 1e3, out


def figure_energy():
    hist = load_history(BASE)
    k0 = summary(BASE)["initial_K"]
    t = hist["t"] * 1e6
    fig = plt.figure(figsize=(156 / 25.4, 5.40), layout="constrained")
    gs = fig.add_gridspec(2, 2, hspace=0.10, wspace=0.08)

    # cumulative work-storage defect of a run: K+Ka+U+Wp+Dtr+Lproj-K0
    def cum_residual(h, kk):
        return (h["K"] + h["Ka"] + h["U"] + h["Wp"] + h["Dtr"] + h["Dbd"]) / kk - 1.0

    # (a) five-channel history, large and small channels on stacked axes
    sub = gs[0, 0].subgridspec(2, 1, height_ratios=(1.55, 1.35), hspace=0.13)
    ax = fig.add_subplot(sub[0])
    hk, = ax.plot(t, hist["K"] / k0, color=OKABE_ITO[0], label="$K/K_0$")
    hw, = ax.plot(t, hist["Wp"] / k0, color=OKABE_ITO[2], label="$W_p/K_0$")
    ax.set_ylabel("fraction of $K_0$", labelpad=2)
    ax.set_title("(a) energy channels", loc="left", pad=3)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(-0.04, 1.06)
    ax.tick_params(labelbottom=False)
    ax.set_yticks([0, 0.5, 1.0])
    ax.legend(handles=[hk, hw], loc="center right", fontsize=7.8,
              handlelength=1.5, borderaxespad=0.3)
    ax2 = fig.add_subplot(sub[1], sharex=ax)
    hu, = ax2.plot(t, hist["U"] / k0, color=OKABE_ITO[1], label="$U/K_0$")
    hd, = ax2.plot(t, hist["Dtr"] / k0, color=OKABE_ITO[3],
                   label="$(L_s{+}L_f)/K_0$")
    hp, = ax2.plot(t, hist["Dbd"] / k0, color=OKABE_ITO[4],
                   label="$L_{\\rm proj}/K_0$")
    hr, = ax2.plot(t, cum_residual(hist, k0), color=GREY, ls="--",
                   lw=1.0, label="$\\sum R_{WU}/K_0$")
    ax2.axhline(0.0, color="#999999", lw=0.6)
    ax2.set_xlim(0, t[-1])
    ax2.set_xticks([0, 20, 40, 60, 80])
    ax2.set_xlabel(r"time ($\mu$s)", labelpad=1)
    ax2.set_ylabel("fraction of $K_0$", labelpad=2)
    ax2.set_ylim(-0.006, 0.049)
    ax2.legend(handles=[hu, hd, hp, hr], loc="upper right", ncol=2,
               fontsize=7.2, columnspacing=0.8, handlelength=1.2,
               borderaxespad=0.15, labelspacing=0.22)

    # (b) transfer dissipation across grids and schemes (linear scale)
    ax = fig.add_subplot(gs[0, 1])
    for name, lab, col, lw in ((COARSE, r"APIC, $h=0.4$", OKABE_ITO[2], 1.2),
                               (BASE, r"APIC, $h=0.2$", OKABE_ITO[0], 1.5),
                               (FINE, r"APIC, $h=0.1$", OKABE_ITO[4], 1.2),
                               (PIC, "PIC, $h=0.2$", OKABE_ITO[1], 1.5),
                               (FLIP095, "FLIP-0.95 (signed)", OKABE_ITO[3], 1.4)):
        if have(name):
            h = load_history(name)
            kk = summary(name)["initial_K"]
            ax.plot(h["t"] * 1e6, h["Dtr"] / kk, color=col, lw=lw, label=lab)
    ax.set_xlim(0, t[-1])
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_ylim(-0.02, 0.62)
    ax.set_xlabel(r"time ($\mu$s)", labelpad=1)
    ax.set_ylabel("$(L_s+L_f)/K_0$", labelpad=2)
    ax.set_title("(b) transfer dissipation", loc="left", pad=3)
    ax.legend(loc="center right", fontsize=7.8, handlelength=1.4,
              labelspacing=0.25)

    # (c) plastic work: scheme and wall comparison
    ax = fig.add_subplot(gs[1, 0])
    for name, lab, col, ls in ((BASE, "APIC, penalty", OKABE_ITO[0], "-"),
                               (PIC, "PIC, penalty", OKABE_ITO[1], "-"),
                               (PROJ, "APIC, projection", OKABE_ITO[3],
                                (0, (4.5, 1.6)))):
        if have(name):
            h = load_history(name)
            kk = summary(name)["initial_K"]
            ax.plot(h["t"] * 1e6, h["Wp"] / kk, color=col, ls=ls, label=lab)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(0, 1.06)
    ax.set_xlabel(r"time ($\mu$s)", labelpad=1)
    ax.set_ylabel("$W_p/K_0$", labelpad=2)
    ax.set_title("(c) plastic work", loc="left", pad=3)
    ax.legend(loc="lower right", fontsize=7.8, handlelength=1.6,
              labelspacing=0.25)

    # (d) time-step sensitivity: cumulative transfer loss and work-storage defect
    ax = fig.add_subplot(gs[1, 1])
    for name, lab, col in ((BASE, r"$\alpha_{\mathrm{CFL}}=0.1$", OKABE_ITO[0]),
                           (DT, r"$\alpha_{\mathrm{CFL}}=0.05$", OKABE_ITO[4])):
        if have(name):
            h = load_history(name)
            kk = summary(name)["initial_K"]
            ax.plot(h["t"] * 1e6, h["Dtr"] / kk, color=col, ls="-",
                    label=lab + ": $(L_s{+}L_f)$")
            ax.plot(h["t"] * 1e6, cum_residual(h, kk), color=col,
                    ls=(0, (2.5, 1.8)), lw=1.0,
                    label=lab + ": $\\sum R_{WU}$")
    ax.set_xlim(0, t[-1])
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel(r"time ($\mu$s)", labelpad=1)
    ax.set_ylabel("fraction of $K_0$", labelpad=2)
    ax.axhline(0.0, color="#999999", lw=0.6)
    ax.set_title("(d) time-step sensitivity", loc="left", pad=3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2,
              fontsize=7.6, handlelength=1.5, labelspacing=0.42,
              columnspacing=0.9, borderaxespad=0.0)

    return fig


def save(fig, stem):
    for ext, root in (("pdf", LATEX / "figures"), ("png", LATEX / "build"), ("png", LATEX / "build" / "zh_figs")):
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{stem}.{ext}"
        fig.savefig(path, dpi=600 if root == LATEX / "figures" else 300, bbox_inches="tight",
                    metadata={"Creator": "make_fig13.py"})
        print("wrote", path)


def main():
    save(figure_geometry(), "fig_taylor_geometry")
    save(figure_energy(), "fig_taylor_energy")


if __name__ == "__main__":
    main()
