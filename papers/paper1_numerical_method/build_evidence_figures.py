"""Rebuild paper figures from archived results; never import or run a solver.

Run from the research workspace:
  ./scripts/run_swarm.sh python papers/paper1_numerical_method/build_evidence_figures.py
"""
import csv
import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["OMP_DYNAMIC"] = os.environ["MKL_DYNAMIC"] = "FALSE"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import NullFormatter
import numpy as np
from cycler import cycler

# Journal figure style (scientific-visualization v1.4 audit).
# The canvas is the 160 mm insertion width of the manuscript, so the point sizes
# below are the printed sizes; colour is redundant with marker and line style.
OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9"]
CANVAS_WIDTH_IN = 160 / 25.4
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.labelsize": 8.5, "axes.titlesize": 8.5, "axes.titleweight": "semibold",
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .7, "axes.edgecolor": "#33383D",
    "axes.axisbelow": True, "grid.color": "#DDE2E8", "grid.linewidth": .5,
    "lines.linewidth": 1.6, "lines.markersize": 5,
    "lines.markerfacecolor": "white", "lines.markeredgewidth": 1.1,
    "xtick.major.width": .7, "ytick.major.width": .7,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.frameon": False, "legend.handlelength": 1.8,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "svg.hashsalt": "mpm-energy-attribution-r1",
    "axes.prop_cycle": cycler(color=OKABE_ITO),
})

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parents[1]
INPUTS = {}
OUTPUTS = []
SOURCE_IDENTITIES = {}
FIGURE_LAYOUTS = {}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_bytes(relative):
    data = (ROOT / relative).read_bytes()
    sha = digest(data)
    assert relative not in INPUTS or INPUTS[relative] == sha, ("input changed during derivation", relative)
    INPUTS[relative] = sha
    return data


def read_json(relative):
    return json.loads(read_bytes(relative))


def source_matches(relative, sha):
    """Freeze mutable source dependencies inside the paper before numerical edits."""
    mutable_source = not relative.startswith("reports/") or relative.endswith(".md")
    snapshot = PAPER / "source_snapshots" / (sha + Path(relative).suffix)
    if mutable_source and snapshot.is_file():
        assert digest(read_bytes(str(snapshot.relative_to(ROOT)))) == sha, snapshot
    else:
        path = ROOT / relative
        if not path.is_file():
            return False
        payload = path.read_bytes()
        if digest(payload) != sha:
            return False
        if mutable_source:
            snapshot.parent.mkdir(exist_ok=True)
            snapshot.write_bytes(payload)
            assert digest(read_bytes(str(snapshot.relative_to(ROOT)))) == sha
        else:
            assert digest(read_bytes(relative)) == sha
    if mutable_source:
        if snapshot not in OUTPUTS:
            OUTPUTS.append(snapshot)
        SOURCE_IDENTITIES[relative + "@" + sha] = str(snapshot.relative_to(ROOT))
    return True


def read_history(directory):
    return list(csv.DictReader(read_bytes(directory + "/history.csv").decode().splitlines()))


def summary(directory):
    return read_json("reports/" + directory + "/summary.json")


def write_csv(name, rows):
    path = PAPER / name
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    OUTPUTS.append(path)


def compact_axis(ax, axis="y", powerlimits=(-2, 4)):
    """Replace runs of leading zeros with an offset multiplier, e.g. 0,2,4 x 1e-5."""
    formatter = matplotlib.ticker.ScalarFormatter(useOffset=False, useMathText=True)
    formatter.set_powerlimits(powerlimits)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(formatter)


def wrap_panel_title(fig, ax, renderer):
    """Break a left-aligned panel title that would collide with its neighbour or
    with the page edge.

    At the 160 mm canvas width a three-panel row gives roughly 50 mm per panel,
    so a long single-line title can be clipped by the exact page size. The label
    is split at a space, never abbreviated.
    """
    title = ax.title
    text = title.get_text()
    if not text:
        return
    box = title.get_window_extent(renderer)
    axes_width = ax.get_window_extent(renderer).width
    fig_right = fig.bbox.x1
    # Hard limit: never run past the right edge of the page. Soft limit: do not
    # run more than 15% past the panel, or the label reads as the neighbour's.
    room = min(axes_width * 1.15, fig_right - box.x0)
    if box.width <= room:
        return
    prefix, sep, body = text.partition(") ")
    words = (body if sep else text).split()
    if len(words) < 2:
        return
    best, best_width = text, None
    for k in range(1, len(words)):
        candidate = " ".join(words[:k]) + "\n" + " ".join(words[k:])
        title.set_text(f"{prefix}) {candidate}" if sep else candidate)
        width = title.get_window_extent(renderer).width
        if width <= room:
            return
        if best_width is None or width < best_width:
            best, best_width = title.get_text(), width
    title.set_text(best)


def save(fig, name, panel_axes=None, size=None, grid=True):
    panels = list(fig.axes if panel_axes is None else panel_axes)
    multirow = any(ax.get_subplotspec().get_gridspec().nrows > 1 for ax in panels)
    width, height = size or (7.1, 5.2 if multirow else 2.65)
    # Re-target every 180 mm design at the 160 mm insertion width, keeping the
    # tuned aspect ratio; point sizes then print at their nominal values.
    scale = CANVAS_WIDTH_IN / width
    fig.set_size_inches(CANVAS_WIDTH_IN, height * scale)
    for i, ax in enumerate(panels):
        title = ax.get_title()
        ax.set_title("")
        ax.set_title(f"({chr(97+i)}) {title}".rstrip(), loc="left",
                     pad=getattr(ax, "_panel_title_pad", 8))
        ax.grid(False, which="minor")
        ax.grid(grid, which="major", **({"alpha": .7} if grid else {}))
        for label in [ax.xaxis.label, ax.yaxis.label]:
            label.set_text(label.get_text().replace("[us]", "[μs]").replace("[um]", "[μm]"))
        for j, line in enumerate(ax.lines):
            if line.get_marker() in ("o", "s", "^", "D") and line.get_linestyle() != "None":
                line.set_linestyle(["-", "--", "-.", ":"][j % 4])
        legend = ax.get_legend()
        if legend:
            for label in legend.get_texts():
                label.set_fontsize(7)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in panels:
        wrap_panel_title(fig, ax, renderer)
    FIGURE_LAYOUTS[name] = dict(width_in=fig.get_figwidth(), height_in=fig.get_figheight(),
        axes=[dict(panel=chr(97+i), bounds=list(ax.get_position().bounds),
                   tight_bbox_pixels=list(ax.get_tightbbox(renderer).bounds))
              for i, ax in enumerate(panels)])
    for extension in ("png", "pdf", "svg"):
        path = PAPER / "figures" / (name + "." + extension)
        metadata = {"Date": None} if extension == "svg" else None
        # Exact page dimensions: a tight bounding box would make the printed size
        # depend on how far the outermost label happens to overshoot.
        fig.savefig(path, dpi=300, bbox_inches=None, metadata=metadata)
        OUTPUTS.append(path)
    plt.close(fig)


def two_body_evidence():
    """Audit archived complete collisions and independently replayed references.

    No solver imports or time integration. Historic references with unavailable
    runner bytes remain explicitly incomplete; a replay has its own identity.
    """
    prefix = "reports/g012/"
    cap = "papers/paper1_numerical_method/reproduction/two_body_reference/"
    groups = {
        "same_time": ["formal_two_body_time_coarse20000_r1",
                      "formal_two_body_time_center40000_r1",
                      "formal_two_body_time_fine80000_r1"],
        "same_space": ["formal_two_body_space4_40000_r1",
                       "formal_two_body_space8_40000_r1",
                       "formal_two_body_n16_cycle40000_r1"],
        "heterogeneous_time": ["formal_two_body_hetero_time_coarse20000_r1",
                               "formal_two_body_hetero_cycle40000_r1",
                               "formal_two_body_hetero_time_fine80000_r1"],
        "heterogeneous_space": ["formal_two_body_hetero_n8_cycle40000_r1"],
    }
    ref_names = ["two_body_FE4_cycle_r2", "two_body_FE4_cycle_r3_halfstep",
                 "two_body_FE8_cycle_r1", "two_body_FE16_cycle_r1",
                 "two_body_heterogeneous_FE4_cycle_r1",
                 "two_body_heterogeneous_FE4_cycle_r2_halfstep",
                 "two_body_heterogeneous_FE8_cycle_r1"]
    archives, package_rows, missing_rows = {}, [], []

    def state(directory):
        with np.load(io.BytesIO(read_bytes(directory + "/state.snapshot.npz")),
                     allow_pickle=False) as a:
            return {k: a[k] for k in a.files}

    def load_package(directory, candidate):
        s = read_json(directory + "/summary.json")
        cfg = read_json(directory + "/config.snapshot.json")
        read_json(directory + "/reference.json")
        read_bytes(directory + "/command.txt")
        read_bytes(directory + "/failure_boundary.md")
        a = state(directory)
        assert digest(read_bytes(directory + "/state.snapshot.npz")) == s["state_sha256"]
        h = np.genfromtxt(io.StringIO(read_bytes(directory + "/history.csv").decode()),
                          names=True, delimiter=",")
        matched, missing = 0, 0
        if candidate:
            roots = list((ROOT / directory / "execution_source").iterdir())
            assert len(roots) == 1
            frozen = str(roots[0].relative_to(ROOT))
            for f, sha in s["frozen_source_files_sha256"].items():
                assert digest(read_bytes(frozen + "/" + f)) == sha, (directory, f)
                matched += 1
            assert digest(read_bytes(frozen + "/config.launch.json")) == s["source_sha256"]["config.launch.json"]
            read_json(frozen + "/execution_snapshot.json")
            assert s["termination"] == "completed_physical_endpoint"
            assert len(h) == s["steps_accepted"] == cfg["steps"]
            assert all(s["checks"].values()) and all(s["independent_full_response"]["checks"].values())
        else:
            for f, sha in s["source_sha256"].items():
                # Replay files live at the frozen capsule root, not the output
                # directory or the concurrently changing numerical workspace.
                relative = cap + f if directory.startswith(cap) else f
                if source_matches(relative, sha):
                    matched += 1
                else:
                    missing += 1
                    missing_rows.append(dict(package=directory, declared_path=f, sha256=sha,
                                             status="historic source bytes not recovered"))
            assert s["termination"] == "completed_independent_two_body_FE_cycle"
            assert len(h) == 1001 and all(s["checks"].values())
        package_rows.append(dict(package=directory, classification=s["classification"],
            termination=s["termination"], history_rows=len(h),
            state_sha256=s["state_sha256"], matched_source_count=matched,
            unavailable_source_count=missing,
            source_scope="frozen execution tree" if candidate else "declared reference dependencies",
            receipt="completion in summary; exit reported in numerical handoff"))
        archives[directory] = (s, cfg, a, h)
        return s, cfg, a, h

    for name in ref_names:
        load_package(prefix + name, False)
    for names in groups.values():
        for name in names:
            load_package(prefix + name, True)

    # The new replay freezes the complete minimal dependency tree separately.
    cap_manifest = read_json(cap + "source_manifest.json")
    for name, sha in cap_manifest.items():
        assert digest(read_bytes(cap + name)) == sha
    read_json(cap + "environment.json")
    replays = []
    for label, old in [("same", "two_body_FE4_cycle_r2"),
                       ("heterogeneous", "two_body_heterogeneous_FE4_cycle_r1")]:
        directory = cap + "runs/" + label + "_r1"
        receipt = read_json(cap + "runs/" + label + "_execution.json")
        assert receipt["exit_code"] == 0
        read_bytes(cap + "runs/" + label + "_stdout.log")
        s, cfg, a, h = load_package(directory, False)
        package_rows[-1]["receipt"] = "paper replay exit_code=0; complete frozen dependencies"
        assert package_rows[-1]["unavailable_source_count"] == 0
        orig = archives[prefix + old][2]
        for key in ("reference_nodes", "corner_mass", "initial_state", "times"):
            np.testing.assert_array_equal(a[key], orig[key])
        replay_gap = float(np.max(abs(a["sampled_states"]-orig["sampled_states"])))
        np.testing.assert_allclose(a["sampled_states"], orig["sampled_states"], rtol=0, atol=1e-10)
        replays.append(dict(label=label, original=prefix+old, replay=directory,
                           maximum_saved_state_difference=replay_gap,
                           elapsed_s=receipt["elapsed_s"], peak_rss_kib=receipt["peak_rss_kib"],
                           source_identity="new; historical SHA not replaced"))

    comparisons, measures, identities, trace_rows = [], [], [], []
    for group, names in groups.items():
        code_ids = set()
        fixed_configs = []
        for name in names:
            directory = prefix + name
            s, cfg, a, h = archives[directory]
            code_ids.add(s["frozen_simulation_code_sha256"])
            if group.endswith("_time"):
                fixed_configs.append({k:v for k,v in cfg.items() if k not in ("dt_s","steps")})
            refname = ("two_body_heterogeneous_FE" if "heterogeneous" in group
                       else "two_body_FE") + str(cfg["cells"]) + "_cycle_" + ("r2" if "heterogeneous" not in group and cfg["cells"] == 4 else "r1")
            rs, rcfg, ref, rh = archives[prefix + refname]
            assert s["independent_full_response"]["reference_summary_sha256"] == digest(read_bytes(prefix+refname+"/summary.json"))
            m, nodes = ref["corner_mass"], ref["reference_nodes"]
            np.testing.assert_allclose(a["corner_mass"], m, atol=2e-12, rtol=0)
            np.testing.assert_allclose(a["reference_nodes"], nodes, atol=5e-16, rtol=0)
            np.testing.assert_allclose(a["sampled_time_s"], ref["times"], atol=1e-13, rtol=0)
            nt, nn = len(ref["times"]), len(m)
            x = ref["sampled_states"][:, :2*nn].reshape(nt, nn, 2)
            v = ref["sampled_states"][:, 2*nn:4*nn].reshape(nt, nn, 2)
            du = a["sampled_u"]-(x-nodes)
            dv = a["sampled_b"]-v
            rms = lambda d: np.sqrt(np.sum(m[None, :, None]*d*d, axis=(1,2))/m.sum())
            ue, ve = rms(du), rms(dv)
            claim = s["independent_full_response"]
            np.testing.assert_allclose([ue.max(), ve.max()],
                                      [claim["max_position_RMS_m"],claim["max_velocity_RMS_mps"]], rtol=2e-5, atol=3e-15)
            energy = h["K_corner_J"]+h["U_elastic_J"]+h["U_contact_J"]
            E0 = float(a["initial_physical_energy_J"])
            drift = np.max(abs(energy-E0))/E0
            np.testing.assert_allclose(energy,h["E_physical_J"],rtol=0,atol=2e-10)
            np.testing.assert_allclose(drift,s["max_physical_energy_relative"],rtol=1e-5,atol=1e-15)
            impulse = abs(h["body0_contact_impulse_Ns"][-1]-ref["sampled_states"][-1,-1])
            np.testing.assert_allclose(impulse,claim["impulse_difference_Ns"],rtol=0,atol=2e-10)
            assert max(abs(h["body0_contact_impulse_Ns"]+h["body1_contact_impulse_Ns"])) < 1e-10
            assert max(abs(h["wall_impulse_Ns"])) == 0
            active = h["gap_min_m"] < 0
            closures = np.flatnonzero(active & ~np.r_[False,active[:-1]])
            releases = np.flatnonzero(~active & np.r_[False,active[:-1]])
            assert len(closures) == claim["closure_count"] == 1
            assert len(releases) == claim["release_count"] == 1
            np.testing.assert_allclose([h["time_s"][closures[0]],h["time_s"][releases[-1]]],
                [claim["first_touch_s"],claim["final_release_s"]],rtol=0,atol=2e-14)
            cut = int(a["body_node_count"])
            mean_speeds = [float(np.dot(a["corner_mass"][sl],a["velocity"][sl,0])/a["corner_mass"][sl].sum())
                           for sl in [slice(None,cut),slice(cut,None)]]
            np.testing.assert_allclose(mean_speeds,claim["final_body_mean_speed_mps"],rtol=0,atol=1e-12)
            comparisons.append(dict(group=group,cells=cfg["cells"],dt_us=cfg["dt_s"]*1e6,
                position_RMS_m=ue.max(),velocity_RMS_mps=ve.max(),impulse_difference_Ns=impulse,
                inertial_energy_relative_peak=drift,max_penetration_m=-h["gap_min_m"].min(),
                momentum_balance_Ns=max(abs(h["axial_momentum_Ns"]-float(a["initial_axial_momentum_Ns"]))),
                next_P2G_feedback=max(h["next_P2G_feedback"]),runtime_s=s["runtime_s"],
                first_touch_s=h["time_s"][closures[0]],final_release_s=h["time_s"][releases[-1]],
                final_body0_mean_speed_mps=mean_speeds[0],final_body1_mean_speed_mps=mean_speeds[1],
                peak_rss_kib=s["peak_rss_kib"],source=directory,
                simulation_sha256=s["frozen_simulation_code_sha256"],reference=prefix+refname))
            # Apply the declared energy/state identities to the complete cycle.
            ids, N = a["point_ids"], a["shape"]
            density = np.full(len(ids), cfg["rho"])
            if "heterogeneous" in group:
                density[len(ids)//2:] = cfg["target_rho"]
            pmass = density*a["quadrature_weight"].ravel()
            rowsum = np.zeros(nn)
            np.add.at(rowsum,ids.ravel(),(pmass[:,None]*N).ravel())
            mass_gap = float(np.max(abs(rowsum-a["corner_mass"])))
            np.testing.assert_allclose(rowsum,a["corner_mass"],rtol=0,atol=2e-12)
            # Work in batches of saved times, with at most ~15 MiB temporaries.
            Kc, Kp, variance = [], [], []
            for k in range(nt):
                b = a["sampled_b"][k]
                vp = np.einsum('pa,pai->pi',N,b[ids])
                Kc.append(.5*np.sum(a["corner_mass"][:,None]*b*b))
                Kp.append(.5*np.sum(pmass[:,None]*vp*vp))
                delta = b[ids]-vp[:,None,:]
                variance.append(.5*np.sum(pmass[:,None,None]*N[:,:,None]*delta*delta))
            Kc,Kp,variance=map(np.asarray,(Kc,Kp,variance))
            identity = np.max(abs((Kc-Kp)-variance))
            assert identity/E0 < 5e-13
            indices=np.rint(a["sampled_time_s"][1:]/cfg["dt_s"]).astype(int)-1
            np.testing.assert_allclose(Kc[1:],h["K_corner_J"][indices],rtol=0,atol=2e-9)
            np.testing.assert_allclose(Kp[1:],h["K_particle_trans_J"][indices],rtol=0,atol=2e-9)
            potential=np.r_[0.,(h["U_elastic_J"]+h["U_contact_J"])[indices]]
            H=Kc+potential; sample=Kp+potential
            balance_identity = np.max(abs((sample-sample[0])-(H-H[0])+(variance-variance[0])))
            assert balance_identity/E0 < 5e-13
            # Endpoint compatibility is checked directly, without claiming an
            # additional executed P2G beyond the archived final step.
            u,b=a["displacement"],a["velocity"]
            D=a["derivatives"]
            F=np.eye(2)[None,:,:]+np.einsum('pai,paj->pij',u[ids]-u[ids][:,:1],D)
            xp0=np.einsum('pa,pai->pi',N,a["reference_nodes"][ids])
            xp=xp0+np.einsum('pa,pai->pi',N,u[ids])
            vp=np.einsum('pa,pai->pi',N,b[ids])
            Cp=np.einsum('pai,paj->pij',b[ids]-b[ids][:,:1],D)@np.linalg.inv(F)
            Ft=xp[:,1]/xp0[:,1]
            fields={"x":(xp,a["particle_x"]),"v":(vp,a["particle_v"]),
                    "C":(Cp,a["particle_C"]),"F":(F,a["particle_F"]),
                    "Ftheta":(Ft,a["particle_Ftheta"])}
            for field,(actual,saved) in fields.items():
                err=float(np.max(abs(actual-saved)))
                np.testing.assert_allclose(actual,saved,rtol=3e-12,atol=3e-12)
                identities.append(dict(source=directory,field=field,maximum_absolute_difference=err,
                                       scope="endpoint algebraic identity; no extra solver step"))
            measures.append(dict(source=directory,group=group,cells=cfg["cells"],dt_us=cfg["dt_s"]*1e6,
                initial_inertial_energy_J=E0,mass_rowsum_difference_kg=mass_gap,
                variance_identity_residual_J=identity,balance_identity_residual_J=balance_identity,
                max_kinetic_measure_gap_J=variance.max(),
                sampled_inertial_energy_relative_peak=np.max(abs(H-H[0]))/H[0],
                sampled_particle_energy_relative_peak=np.max(abs(sample-sample[0]))/sample[0],
                saved_states=nt))
            if name == "formal_two_body_hetero_cycle40000_r1":
                trace_rows=[dict(time_ms=t*1e3,inertial_balance_J=hh-H[0],
                    particle_balance_J=ss-sample[0],kinetic_measure_gap_J=d,
                    variance_identity_residual_J=(kc-kp)-d)
                    for t,hh,ss,d,kc,kp in zip(a["sampled_time_s"],H,sample,variance,Kc,Kp)]
        if len(names)>1:
            assert len(code_ids)==1,(group,code_ids)
        if fixed_configs:
            assert all(c==fixed_configs[0] for c in fixed_configs), group

    sensitivity=[]
    for kind,left,right in [("same_reference_time","two_body_FE4_cycle_r2","two_body_FE4_cycle_r3_halfstep"),
                            ("heterogeneous_reference_time","two_body_heterogeneous_FE4_cycle_r1","two_body_heterogeneous_FE4_cycle_r2_halfstep"),
                            ("same_space4_8","two_body_FE4_cycle_r2","two_body_FE8_cycle_r1"),
                            ("same_space8_16","two_body_FE8_cycle_r1","two_body_FE16_cycle_r1"),
                            ("heterogeneous_space4_8","two_body_heterogeneous_FE4_cycle_r1","two_body_heterogeneous_FE8_cycle_r1")]:
        a,b=archives[prefix+left][2],archives[prefix+right][2]
        distances=np.linalg.norm(a["reference_nodes"][:,None,:]-b["reference_nodes"][None,:,:],axis=2)
        ix=distances.argmin(axis=1)
        assert distances[np.arange(len(ix)),ix].max()<1e-14
        errors=[]
        for block in [0,1]:
            fields=[]
            for q in [a,b]:
                n=len(q["corner_mass"])
                fields.append(q["sampled_states"][:,block*2*n:(block+1)*2*n].reshape(1001,n,2))
            d=fields[0]-fields[1][:,ix,:]
            errors.append(np.sqrt(np.sum(a["corner_mass"][None,:,None]*d*d,axis=(1,2))/a["corner_mass"].sum()).max())
        sensitivity.append(dict(kind=kind,left=prefix+left,right=prefix+right,
                                position_RMS_m=errors[0],velocity_RMS_mps=errors[1],
                                scope="common coarse nodes; empirical sensitivity only"))

    write_csv("two_body_package_audit.csv",package_rows)
    write_csv("two_body_historic_source_gaps.csv",missing_rows)
    write_csv("two_body_reference_replays.csv",replays)
    write_csv("two_body_response_comparison.csv",comparisons)
    write_csv("two_body_reference_sensitivity.csv",sensitivity)
    write_csv("two_body_energy_measure_audit.csv",measures)
    write_csv("two_body_endpoint_state_audit.csv",identities)
    write_csv("two_body_heterogeneous_energy_history.csv",trace_rows)
    fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    for group,label in [("same_time","Identical properties"),("heterogeneous_time","Contrasting properties")]:
        rows=[r for r in comparisons if r["group"]==group]
        dt=[r["dt_us"] for r in rows]
        axes[0,0].loglog(dt,[r["velocity_RMS_mps"] for r in rows],'o-',label=label)
        axes[0,1].loglog(dt,[r["inertial_energy_relative_peak"] for r in rows],'o-',label=label)
    axes[0,0].set(xlabel="Time step [μs]",ylabel="Peak velocity difference [m/s]",title="Temporal response")
    axes[0,1].set(xlabel="Time step [μs]",ylabel="Inertial energy deviation",title="Inertial balance")
    for ax in axes[0,:]:
        ax.set_xticks([.0625,.125,.25],["0.0625","0.125","0.25"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    t=np.array([r["time_ms"] for r in trace_rows])
    for key,label in [("inertial_balance_J","Inertial"),("particle_balance_J","Particle-sampled")]:
        axes[1,0].plot(t,[r[key] for r in trace_rows],label=label)
    axes[1,0].set(xlabel="Time [ms]",ylabel="Energy change [J]",title="Energy measures")
    axes[1,1].semilogy(t,np.maximum(1e-14,np.array([r["kinetic_measure_gap_J"] for r in trace_rows])),label="Kinetic variance")
    axes[1,1].semilogy(t,np.maximum(1e-14,abs(np.array([r["variance_identity_residual_J"] for r in trace_rows]))),label="Identity residual")
    axes[1,1].set(xlabel="Time [ms]",ylabel="Magnitude [J]",title="Variance identity")
    for ax in axes.flat:
        ax.grid(alpha=.25);ax.legend(fontsize=8)
    save(fig,"fig_two_body_verification")
    return dict(packages=len(package_rows),full_cycles=len(comparisons),reference_replays=replays,
                historic_source_gaps=len(missing_rows),endpoint_fields=len(identities),
                max_energy_identity_residual_J=max(r["variance_identity_residual_J"] for r in measures),
                status="finite elastic controls; no blind diagnostic validation or continuum certification")


def supplementary_resolution_evidence():
    """Recompute S5 from frozen elastic archives, without numerical integration."""
    prefix = "reports/g012/"
    names = [
        "formal_two_body_space4_40000_current_r1",
        "formal_two_body_space8_time_coarse20000_current_r1",
        "formal_two_body_space8_40000_current_r1",
        "formal_two_body_space8_time_fine80000_current_r1",
        "formal_two_body_n16_cycle40000_current_r1",
    ]
    loaded, reference_cache, rows, identity_rows = {}, {}, [], []

    def state(directory):
        with np.load(io.BytesIO(read_bytes(directory + "/state.snapshot.npz")),
                     allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}

    def load(directory):
        s = read_json(directory + "/summary.json")
        cfg = read_json(directory + "/config.snapshot.json")
        for filename in ("command.txt", "reference.json", "failure_boundary.md"):
            read_bytes(directory + "/" + filename)
        a = state(directory)
        assert digest(read_bytes(directory + "/state.snapshot.npz")) == s["state_sha256"]
        h = np.genfromtxt(io.StringIO(read_bytes(directory + "/history.csv").decode()),
                          names=True, delimiter=",")
        roots = list((ROOT / directory / "execution_source").iterdir())
        assert len(roots) == 1
        frozen = str(roots[0].relative_to(ROOT))
        for path, sha in s["frozen_source_files_sha256"].items():
            assert digest(read_bytes(frozen + "/" + path)) == sha, (directory, path)
        assert digest(read_bytes(frozen + "/config.launch.json")) == s["source_sha256"]["config.launch.json"]
        read_json(frozen + "/execution_snapshot.json")
        assert s["termination"] == "completed_physical_endpoint"
        assert all(s["checks"].values())
        assert all(s["independent_full_response"]["checks"].values())
        identity_rows.append(dict(package=directory, code_sha256=s["frozen_simulation_code_sha256"],
                                  state_sha256=s["state_sha256"], frozen_source=frozen,
                                  classification=s["classification"]))
        return s, cfg, a, h

    for name in names:
        directory = prefix + name
        s, cfg, a, h = load(directory)
        loaded[name] = (s, cfg, a, h)
        n = cfg["cells"]
        refdir = prefix + f"two_body_FE{n}_cycle_" + ("r2" if n == 4 else "r1")
        rs = read_json(refdir + "/summary.json")
        assert digest(read_bytes(refdir + "/summary.json")) == s["independent_full_response"]["reference_summary_sha256"]
        if refdir not in reference_cache:
            reference_cache[refdir] = state(refdir)
        ref = reference_cache[refdir]
        assert digest(read_bytes(refdir + "/state.snapshot.npz")) == rs["state_sha256"]
        m, nodes = ref["corner_mass"], ref["reference_nodes"]
        np.testing.assert_allclose(a["corner_mass"], m, rtol=0, atol=2e-12)
        np.testing.assert_allclose(a["sampled_time_s"], ref["times"], rtol=0, atol=1e-13)
        nt, nn = len(ref["times"]), len(m)
        x = ref["sampled_states"][:, :2*nn].reshape(nt, nn, 2)
        v = ref["sampled_states"][:, 2*nn:4*nn].reshape(nt, nn, 2)
        rms = lambda d: np.sqrt(np.sum(m[None, :, None]*d*d, axis=(1, 2))/m.sum())
        ue = float(rms(a["sampled_u"]-(x-nodes)).max())
        ve = float(rms(a["sampled_b"]-v).max())
        response = s["independent_full_response"]
        np.testing.assert_allclose([ue, ve], [response["max_position_RMS_m"],
            response["max_velocity_RMS_mps"]], rtol=2e-5, atol=3e-15)
        energy = h["K_corner_J"] + h["U_elastic_J"] + h["U_contact_J"]
        initial = float(a["initial_physical_energy_J"])
        energy_peak = float(np.max(abs(energy-initial))/initial)
        np.testing.assert_allclose(energy, h["E_physical_J"], rtol=0, atol=2e-10)
        np.testing.assert_allclose(energy_peak, s["max_physical_energy_relative"], rtol=2e-7, atol=3e-15)
        assert len(h) == cfg["steps"] == s["steps_accepted"]
        assert abs(s["endpoint_s"]-.005) < 1e-13
        assert response["closure_count"] == response["release_count"] == 1
        rows.append(dict(cells=n, dt_us=cfg["dt_s"]*1e6, steps=len(h),
            saved_velocity_RMS_mps=ve, saved_position_RMS_m=ue,
            final_impulse_difference_Ns=response["impulse_difference_Ns"],
            max_internal_Hh_deviation=energy_peak,
            energy_definition="H_h=K_corner+U_elastic+U_contact; not E_samp",
            reference=refdir, source=directory))
    assert len({s["frozen_simulation_code_sha256"] for s, _, _, _ in loaded.values()}) == 1
    time_rows = [row for row in rows if row["cells"] == 8]
    fixed = [{k: v for k, v in loaded[name][1].items() if k not in ("dt_s", "steps")}
             for name in names[1:4]]
    assert fixed[0] == fixed[1] == fixed[2]
    write_csv("supplement_resolution_time.csv", time_rows)
    write_csv("supplement_resolution_space.csv", [rows[0], rows[2], rows[4]])

    adjacent = []
    for lo, hi in [(names[0], names[2]), (names[2], names[4])]:
        left, right = loaded[lo][3], loaded[hi][3]
        np.testing.assert_allclose(left["time_s"], right["time_s"], rtol=0, atol=1e-13)
        adjacent.append(dict(pair=f"{loaded[lo][1]['cells']} to {loaded[hi][1]['cells']}",
            body_mean_velocity_difference_mps=max(float(np.max(abs(right[key]-left[key])))
                for key in ("mean_body0_velocity_mps", "mean_body1_velocity_mps")),
            impulse_difference_Ns=max(float(np.max(abs(right[key]-left[key])))
                for key in ("body0_contact_impulse_Ns", "body1_contact_impulse_Ns")),
            gap_difference_m=float(np.max(abs(right["gap_min_m"]-left["gap_min_m"]))),
            observable="body means; not a spatial velocity-field RMS",
            coarse_source=prefix+lo, fine_source=prefix+hi))
    write_csv("supplement_resolution_adjacent.csv", adjacent)
    for audit in ("two_body_current_three_time_r1", "two_body_current_three_space_r1"):
        obj = read_json(prefix+audit+"/summary.json")
        for path, sha in obj["input_sha256"].items():
            assert digest(read_bytes(path)) == sha, path

    restart_dir = prefix + "full_endpoint_restart_current_r2"
    restart = read_json(restart_dir + "/summary.json")
    assert all(restart["checks"].values()) and restart["exit_code"] == 0
    for filename in ("command.txt", "failure_boundary.md", "config.snapshot.json",
                     "reference.json", "test.source_snapshot.py", "spec.source_snapshot.md"):
        read_bytes(restart_dir + "/" + filename)
    branches = {branch: load(restart_dir+"/"+branch) for branch in ("continuous", "resumed")}
    for branch in branches:
        assert digest(read_bytes(restart_dir+"/"+branch+"/summary.json")) == restart["branch_summary_sha256"][branch]
        assert branches[branch][0]["frozen_simulation_code_sha256"] == loaded[names[0]][0]["frozen_simulation_code_sha256"]
    continuous, resumed = branches["continuous"][2], branches["resumed"][2]
    fields = [key for key in continuous if not key.startswith("sampled_")]
    assert set(continuous) == set(resumed)
    for key in fields:
        np.testing.assert_array_equal(continuous[key], resumed[key], err_msg=key)
    assert read_bytes(restart_dir+"/continuous/history.csv") == read_bytes(restart_dir+"/resumed/history.csv")
    checkpoint = state(restart_dir+"/checkpoint")
    checkpoint_summary = read_json(restart_dir+"/checkpoint/summary.json")
    assert digest(read_bytes(restart_dir+"/checkpoint/summary.json")) == restart["branch_summary_sha256"]["checkpoint"]
    assert int(checkpoint["step"]) == branches["resumed"][0]["steps_restored"] == 101
    assert len(resumed["sampled_time_s"]) == len(continuous["sampled_time_s"])+1
    for time_index, time in enumerate(continuous["sampled_time_s"]):
        hit = np.flatnonzero(resumed["sampled_time_s"] == time)
        assert len(hit) == 1
        for key in continuous:
            if key.startswith("sampled_"):
                np.testing.assert_array_equal(continuous[key][time_index], resumed[key][hit[0]])
    write_csv("supplement_restart_audit.csv", [dict(endpoint_s=.005, restored_step=101,
        history_rows=len(branches["continuous"][3]), equal_dynamic_fields=len(fields),
        equal_common_saved_frames=len(continuous["sampled_time_s"]),
        extra_checkpoint_frames=1, source=restart_dir,
        scope="same-machine archived continuous/restart equality; no new integration")])
    write_csv("supplement_resolution_sources.csv", identity_rows)

    fig, axes = plt.subplots(1, 3, layout="constrained")
    # Panel (c) carries a long title and x-label that would run off the exact
    # page edge; reserve right-hand room before the layout is solved. The short
    # (a) title now clears the (b) y-axis label on its own, so only a small extra
    # column pad is needed; a wide pad squeezed the 0.0625 tick label.
    fig.get_layout_engine().set(rect=(0, 0, .94, 1), w_pad=.12)
    x = [row["dt_us"] for row in time_rows]
    for key, label, marker in [("saved_velocity_RMS_mps", "Velocity RMS", "o"),
                               ("final_impulse_difference_Ns", "Final impulse", "s"),
                               ("max_internal_Hh_deviation", r"$H_h$ balance", "^")]:
        y = np.array([row[key] for row in time_rows])
        axes[0].plot(x, y/y[0], marker=marker, label=label)
    axes[0].set(xscale="log", yscale="log", xlabel="Time step [μs]",
                ylabel="Value / coarse-step value [-]", title="Level 8\ntime steps")
    axes[0].set_xticks(x, ["0.25", "0.125", "0.0625"])
    axes[0].xaxis.set_minor_formatter(NullFormatter())
    axes[0].invert_xaxis()
    # Head-room above the ratio curves so the key never sits on a data line.
    axes[0].set_ylim(top=3.4)
    axes[0].legend(loc="upper left")
    axes[1].plot([0, 1], [row["body_mean_velocity_difference_mps"] for row in adjacent], "o-", color="#009E73")
    axes[1].set(yscale="log", xticks=[0, 1], xticklabels=["4 → 8", "8 → 16"],
                xlabel="Adjacent material levels", ylabel="Peak body-mean difference [m/s]",
                title="Between spatial levels")
    space = [rows[0], rows[2], rows[4]]
    axes[2].plot([4, 8, 16], [row["saved_velocity_RMS_mps"] for row in space], "s-", color="#CC79A7")
    axes[2].set(xscale="log", yscale="log", xlabel="Material cells per direction",
                ylabel="Peak saved field RMS [m/s]", title="Same-space FE\ncomparison")
    axes[2].set_xticks([4, 8, 16], ["4", "8", "16"])
    axes[2].xaxis.set_minor_formatter(NullFormatter())
    save(fig, "fig_supplement_resolution", size=(7.1, 2.75))
    return dict(cases=5, restart_branches=2, numerical_integration=False,
                source_identity=loaded[names[0]][0]["frozen_simulation_code_sha256"],
                dynamic_fields_equal=len(fields), common_saved_frames_equal=len(continuous["sampled_time_s"]),
                time_velocity_reduction=[time_rows[i]["saved_velocity_RMS_mps"]/time_rows[i+1]["saved_velocity_RMS_mps"] for i in (0, 1)],
                energy="archive physical_energy field denotes H_h, not particle-sampled energy",
                limit="distinct spatial observables; no continuum error or certified order")


def external_geometry_events():
    """S6: preserve the historical G-014 geometry/event identity."""
    prefix = "reports/g014/"
    names = {"reference": "conformal_gap_reference_5ms_current_r1",
             "candidate": "conformal_gap_production_5ms_current_r1"}
    histories, states, summaries, event_rows, source_rows = {}, {}, {}, [], []
    for branch, name in names.items():
        directory = prefix + name
        s = read_json(directory + "/summary.json")
        cfg = read_json(directory + "/config.snapshot.json")
        for filename in ("command.txt", "reference.json", "failure_boundary.md"):
            read_bytes(directory + "/" + filename)
        payload = read_bytes(directory + "/initial_state.npz")
        assert digest(payload) == s["initial_state_sha256"]
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            a = {key: archive[key] for key in archive.files}
        for relative, sha in s["source_sha256"].items():
            matched = source_matches(relative, sha)
            assert matched, (directory, relative, "historical source unavailable")
            source_rows.append(dict(package=directory, source=relative, sha256=sha,
                snapshot=SOURCE_IDENTITIES[relative + "@" + sha], verified=matched))
        h = np.genfromtxt(io.StringIO(read_bytes(directory + "/history.csv").decode()),
                          names=True, delimiter=",")
        assert len(h) == 50001 and abs(h["time_s"][-1] - .005) < 1e-14
        np.testing.assert_allclose(np.diff(h["time_s"]), 1e-7, rtol=0, atol=1e-17)
        assert cfg["dt_s"] == 1e-7 and cfg["endpoint_s"] == .005
        assert all(s["checks"].values()) and np.all(a["displacement"] == 0)
        keys = ("min_gap_m", "contact_potential_J", "kinetic_J", "elastic_J",
                "mechanical_delta_J", "axial_momentum_delta_Ns", "velocity_rms", "position_rms")
        assert all(np.all(np.isfinite(h[key])) for key in keys)
        energy = h["kinetic_J"] + h["elastic_J"] + h["contact_potential_J"]
        np.testing.assert_allclose(energy-energy[0], h["mechanical_delta_J"], rtol=0, atol=3e-12)
        initial_k = .5*np.sum(a["corner_mass"][:, None]*a["velocity"]**2)
        np.testing.assert_allclose(initial_k, energy[0], rtol=0, atol=3e-12)
        faces, nodes = a["face_pairs"], a["reference_nodes"]
        target, lead = nodes[faces[1]], nodes[faces[0]]
        tangent = target[:, 1]-target[:, 0]
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))
        gaps = np.einsum("fki,fi->fk", target-lead, normal)
        np.testing.assert_allclose(gaps.min(), h["min_gap_m"][0], rtol=0, atol=1e-14)
        np.testing.assert_allclose(target-lead, np.broadcast_to([50e-6, 0.], target.shape),
                                   rtol=0, atol=1e-14)
        first = np.flatnonzero(h["min_gap_m"] < 0)[0]
        release = np.flatnonzero((h["min_gap_m"] >= 0) & (np.arange(len(h)) > first))[0]
        assert np.all(h["min_gap_m"][release:] >= 0)
        assert np.all(h["contact_potential_J"][release:] == 0)
        peak = int(np.argmin(h["min_gap_m"]))
        assert first < peak < release < len(h)-1
        cut = int(faces[1].min())
        # Geometric partition, not the legacy adapter's len(nodes)//2 diagnostic cut.
        assert cut == 1185 and len(nodes)-cut == 30
        np.testing.assert_array_equal(a["velocity"][:cut], np.tile([1., 0.], (cut, 1)))
        np.testing.assert_array_equal(a["velocity"][cut:], np.zeros((len(nodes)-cut, 2)))
        event_rows.append(dict(branch=branch, initial_min_normal_gap_m=float(gaps.min()),
            axial_offset_m=50e-6, first_negative_gap_time_s=float(h["time_s"][first]),
            peak_overlap_time_s=float(h["time_s"][peak]), peak_overlap_m=float(-h["min_gap_m"][peak]),
            first_nonnegative_gap_after_contact_s=float(h["time_s"][release]),
            final_min_gap_m=float(h["min_gap_m"][-1]),
            peak_contact_potential_J=float(h["contact_potential_J"].max()),
            initial_Hh_J=float(energy[0]), final_Hh_change_J=float(energy[-1]-energy[0]),
            max_absolute_Hh_change_J=float(abs(energy-energy[0]).max()),
            max_relative_Hh_change=float(abs(energy-energy[0]).max()/energy[0]),
            max_absolute_axial_momentum_change_Ns=float(abs(h["axial_momentum_delta_Ns"]).max()),
            recorded_runtime_s=s["runtime_s"], recorded_peak_rss_KiB=s["peak_rss_kib"],
            classification=s["classification"], source=directory))
        histories[branch], states[branch], summaries[branch] = h, a, s
    for key in states["reference"]:
        np.testing.assert_array_equal(states["reference"][key], states["candidate"][key])
    ref, cand = histories["reference"], histories["candidate"]
    np.testing.assert_array_equal(ref["time_s"], cand["time_s"])
    observations = [("min_gap_m", "m", "minimum signed normal gap"),
                    ("contact_potential_J", "J", "stored contact potential"),
                    ("velocity_rms", "m/s", "difference of unweighted component RMS magnitudes; not field RMS error"),
                    ("position_rms", "m", "difference of unweighted displacement component RMS magnitudes; not field RMS error"),
                    ("mechanical_delta_J", "J", "difference of absolute H_h changes; identical initial H_h")]
    comparison = [dict(observable=key, unit=unit, max_common_time_absolute_difference=float(
        abs(cand[key]-ref[key]).max()), interpretation=meaning, common_times=len(ref))
        for key, unit, meaning in observations]
    write_csv("external_geometry_events.csv", event_rows)
    write_csv("external_geometry_observables.csv", comparison)
    write_csv("external_geometry_sources.csv", source_rows)
    read_bytes(prefix + "G014_CONFORMAL_5MS_AUDIT_20261012.md")
    read_bytes("reports/numerical_handoff_20261012_g014.md")

    fig = plt.figure(figsize=(7.1, 4.25), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[.8, 2.1])
    geometry = fig.add_subplot(gs[0, :])
    gap_ax, contact_ax = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    a = states["reference"]
    nodes, faces = a["reference_nodes"], a["face_pairs"]
    cut = int(faces[1].min())
    for subset, color, label in [(nodes[:cut], "#0072B2", "Approaching body"),
                                  (nodes[cut:], "#D55E00", "Matching target")]:
        geometry.scatter(subset[:, 0], subset[:, 1], s=1.4, color=color, label=label, zorder=2)
    for side, color in [(0, "#0072B2"), (1, "#D55E00")]:
        surface = np.r_[faces[side, :, 0], faces[side, -1, 1]]
        geometry.plot(nodes[surface, 0], nodes[surface, 1], color=color, lw=1)
    geometry.set(xlabel="Axial coordinate Z [m]", ylabel="Radius R [m]",
                 title="Initial material geometry", ylim=(-.02, .42))
    geometry.set_aspect("equal", adjustable="box")
    geometry.set_yticks([0, .325], ["0", "0.325"])
    geometry.annotate("1 m/s", xy=(3.6, .395), xytext=(2.8, .395), va="center",
                      arrowprops=dict(arrowstyle="->", lw=.8, color="#0072B2"), color="#0072B2")
    geometry.legend(loc="lower right", ncol=2, bbox_to_anchor=(1, 1.12), markerscale=3)
    for ax, key, factor, title, ylabel in [
        (gap_ax, "min_gap_m", 1e3, "Signed minimum gap", "Minimum normal gap [mm]"),
        (contact_ax, "contact_potential_J", 1., "Contact loading and unloading", "Contact potential [J]")]:
        ax.plot(cand["time_s"]*1e3, cand[key]*factor, color="#0072B2", label="Retained material")
        idx = np.arange(0, len(ref), 2500)
        ax.plot(ref["time_s"][idx]*1e3, ref[key][idx]*factor, "o", color="#D55E00",
                ms=3, label="Q4/RK4 reference")
        ax.axvline(event_rows[0]["first_nonnegative_gap_after_contact_s"]*1e3,
                   color="#666666", lw=.8, ls=":")
        ax.set(xlabel="Time [ms]", ylabel=ylabel, title=title, xlim=(0, 5))
    gap_ax.axhline(0, color="#666666", lw=.7)
    gap_ax.text(.46, .9, "Release: 4.8773 ms", transform=gap_ax.transAxes, fontsize=8)
    contact_ax.legend(loc="lower center", bbox_to_anchor=(.52, .02), fontsize=7.5)
    save(fig, "fig_external_geometry_events", panel_axes=[geometry, gap_ax, contact_ax],
         size=(7.1, 4.25))
    return dict(history_rows_per_branch=len(ref), events=event_rows, scalar_comparisons=comparison,
                initial_states_identical=True, source_entries=len(source_rows),
                raw_classifications={k: v["classification"] for k, v in summaries.items()},
                field_error_available=False, full_cycle_reference_refinement_available=False,
                numerical_integration=False,
                limits=["Persistent manufactured external geometry; not experimental validation",
                        "RMS-magnitude differences are not vector-field RMS differences",
                        "Legacy active_segments counts points in reference but segments in candidate",
                        "No archived full-state, body impulse or centre-of-mass separation comparison",
                        "Legacy adapter overwrites body_node_count with half the total node count; body diagnostics excluded",
                        "G-014 is a single full-cycle reference step; its scope is not upgraded by G-015"])


def two_body_geometry_fields():
    """Build geometry, response-field, and kinetic-measure panels from archived states.

    The particle contribution is the directly evaluated kinetic-measure term
    used in the variance identity. It is not labelled as dissipation.
    """
    directory = "reports/g012/formal_two_body_hetero_cycle40000_r1"
    reference_directory = "reports/g012/two_body_heterogeneous_FE4_cycle_r2_halfstep"
    summary_data = read_json(directory + "/summary.json")
    cfg = read_json(directory + "/config.snapshot.json")
    history = read_history(directory)
    with np.load(io.BytesIO(read_bytes(directory + "/state.snapshot.npz")), allow_pickle=False) as z:
        ref_nodes = z["reference_nodes"]
        corner_mass = z["corner_mass"]
        point_ids = z["point_ids"]
        shape = z["shape"]
        quad_weight = z["quadrature_weight"]
        sampled_u = z["sampled_u"]
        sampled_b = z["sampled_b"]
        sampled_time = z["sampled_time_s"]
    with np.load(io.BytesIO(read_bytes(reference_directory + "/state.snapshot.npz")), allow_pickle=False) as z:
        ref_sampled = z["sampled_states"]
    n_nodes = len(ref_nodes)
    assert sampled_u.shape[1:] == (n_nodes, 2)
    assert ref_sampled.shape[1] == 4 * n_nodes + 1
    hist_gap = np.asarray([float(row["gap_min_m"]) for row in history])
    hist_time = np.asarray([float(row["time_s"]) for row in history])
    peak_time = hist_time[int(np.argmin(hist_gap))]
    release_time = summary_data["independent_full_response"]["final_release_s"]
    event_indices = [int(np.argmin(abs(sampled_time - event)))
                     for event in (0.0, peak_time, release_time)]
    assert len(set(event_indices)) == 3
    event_labels = ["Initial", "Compression frame", "Release frame"]
    density = np.full(len(point_ids), cfg["rho"])
    density[len(point_ids) // 2:] = cfg["target_rho"]
    pmass = density * quad_weight.ravel()
    max_index = event_indices[min(1, len(event_indices) - 1)]
    u = sampled_u[max_index]
    b = sampled_b[max_index]
    x = ref_nodes + u
    ids = point_ids
    vp = np.einsum("pa,pai->pi", shape, b[ids])
    xp0 = np.einsum("pa,pai->pi", shape, ref_nodes[ids])
    xp = xp0 + np.einsum("pa,pai->pi", shape, u[ids])
    dp = 0.5 * pmass * np.sum(shape * np.sum((b[ids] - vp[:, None, :]) ** 2, axis=2), axis=1)
    ref_velocity = ref_sampled[max_index, 2 * n_nodes:4 * n_nodes].reshape(n_nodes, 2)
    velocity_error = np.linalg.norm(b - ref_velocity, axis=1)
    dk = 0.5 * np.sum(corner_mass[:, None] * b * b) - 0.5 * np.sum(pmass[:, None] * vp * vp)
    assert abs(np.sum(dp) - dk) < 1e-9
    initial_gap = float(ref_nodes[n_nodes // 2:, 0].min() - ref_nodes[:n_nodes // 2, 0].max())
    event_gaps = [initial_gap if index == 0 else
                  float(hist_gap[int(np.argmin(abs(hist_time - sampled_time[index])))])
                  for index in event_indices]
    write_csv("two_body_geometry_field_summary.csv", [
        dict(event=label, saved_index=index, time_ms=float(sampled_time[index]) * 1e3,
             gap_min_m=gap,
             velocity_error_max_mps=float(np.max(np.linalg.norm(sampled_b[index] - ref_sampled[index, 2*n_nodes:4*n_nodes].reshape(n_nodes, 2), axis=1)))
             ) for label, index, gap in zip(event_labels, event_indices, event_gaps)
    ])
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.6), layout="constrained")
    # Row-2 titles sit under row-1 axis labels; widen the inter-row gap so
    # "(d) Axial velocity" does not touch the "z [m]" label of panel (a).
    fig.get_layout_engine().set(h_pad=.15)
    for ax, label, index, gap in zip(axes[0], event_labels, event_indices, event_gaps):
        current = ref_nodes + sampled_u[index]
        for body, color in enumerate(("#0072B2", "#D55E00")):
            mesh = current[body*n_nodes//2:(body+1)*n_nodes//2].reshape(cfg["cells"]+1, cfg["cells"]+1, 2)
            for line in [*mesh, *mesh.transpose(1, 0, 2)]:
                ax.plot(line[:, 0], line[:, 1], color=color, linewidth=.7)
            ax.scatter(mesh[..., 0], mesh[..., 1], s=5, c=color, zorder=3)
        ax.set_aspect("equal", adjustable="box")
        ax.set(title=label, xlabel="z [m]", ylabel="r [m]")
        ax.text(.02, 1.02, f"t = {sampled_time[index]*1e3:.3f} ms\ng = {gap*1e3:.4f} mm",
                transform=ax.transAxes, fontsize=7.5, va="bottom", linespacing=1.15)
        ax._panel_title_pad = 24
    fields = [(x, b[:, 0], "Axial velocity", "$v_z$ [m/s]", "viridis"),
              (x, velocity_error*1e6, "Difference to FE", "$|v-v_{FE}|$ [μm/s]", "magma"),
              (xp, dp*1e6, "Local variance", "$d_p$ [μJ]", "cividis")]
    for ax, (points, values, title, label, cmap) in zip(axes[1], fields):
        sc = ax.scatter(points[:, 0], points[:, 1], c=values, s=10, cmap=cmap)
        ax.set(title=title, xlabel="z [m]", ylabel="r [m]")
        ax.set_aspect("equal", adjustable="box")
        cb = fig.colorbar(sc, ax=ax, orientation="horizontal", pad=.25, fraction=.10, aspect=18)
        cb.set_label(label, fontsize=8)
        cb.locator = matplotlib.ticker.MaxNLocator(3)
        cb.update_ticks()
        cb.ax.tick_params(labelsize=7.5)
    for ax in axes.flat:
        ax.set_xlim(.975, 1.525); ax.set_ylim(1.225, 1.525)
        ax.set_xticks([1, 1.25, 1.5]); ax.set_yticks([1.25, 1.5])
        ax.tick_params(labelsize=8)
    save(fig, "fig_two_body_geometry_fields", panel_axes=axes.flat, size=(7.1, 4.6), grid=False)
    return dict(events=len(event_indices), max_measure_contribution_J=float(np.max(dp)),
                total_measure_contribution_J=float(np.sum(dp)),
                max_velocity_field_difference_mps=float(np.max(velocity_error)),
                source=directory, reference=reference_directory,
                scope="archived accepted states; no solver rerun")


def method_geometry():
    """Minimalist native-SVG schematic: axisymmetric collision, material/observation spaces, and update.

    Typography sized for >= 7.5 pt printed legibility at elsarticle 390.5 pt linewidth
    (viewBox 800 -> scale 0.488 pt/px, so 14-16 px SVG text prints at 7.5-8.5 pt).
    """
    import math
    sans = "'Liberation Sans', 'Noto Sans', 'DejaVu Sans', Helvetica, Arial, sans-serif"
    mathf = "'DejaVu Serif', 'Liberation Serif', 'Times New Roman', serif"

    def curved_obs(x1, y1, cx, cy, x2, y2, color):
        dx, dy = x2 - cx, y2 - cy
        return (
            f'<path d="M {x1:.1f},{y1:.1f} Q {cx:.1f},{cy:.1f} {x2:.1f},{y2:.1f}" '
            f'fill="none" stroke="{color}" stroke-width="1.25" stroke-dasharray="2.6,2" stroke-linecap="round"/>\n    '
            + _svg_arrowhead(x2, y2, dx, dy, 3.8, color)
        )

    # Panel (a): Body 0 (x=100..188, y=78..166) and Body 1 (x=252..340, y=78..166), gap=64px
    b0_x, b1_x, by, bw = 100, 252, 78, 88
    b_mesh = []
    for bx, col in ((b0_x, "#B3D4E8"), (b1_x, "#F1C39E")):
        for k in (1, 2, 3):
            off = bw * k / 4.0
            b_mesh.append(f'<line x1="{bx + off:.1f}" y1="{by}" x2="{bx + off:.1f}" y2="{by + bw}" stroke="{col}" stroke-width="0.7"/>')
            b_mesh.append(f'<line x1="{bx}" y1="{by + off:.1f}" x2="{bx + bw}" y2="{by + off:.1f}" stroke="{col}" stroke-width="0.7"/>')

    pair_svg = []
    for k in (0.5, 1.5, 2.5, 3.5):
        py = by + bw * k / 4.0
        if k in (0.5, 3.5):
            pair_svg.append(
                f'<line x1="{b0_x + bw + 3}" y1="{py:.1f}" x2="{b1_x - 3}" y2="{py:.1f}" '
                f'stroke="#94A3B8" stroke-width="0.9" stroke-dasharray="2.5,2.5"/>'
            )
        pair_svg.append(f'<circle cx="{b0_x + bw}" cy="{py:.1f}" r="2.4" fill="#005A8D"/>')
        pair_svg.append(f'<circle cx="{b1_x}" cy="{py:.1f}" r="2.4" fill="#AD4900"/>')

    # Panel (b): 5x5 Eulerian background grid (28px cells = 140x140 at x=420..560, y=72..212)
    # Centered 96x96 Q4 material cell at x=442..538, y=94..190 (22px margin all 4 sides).
    # Top-right Gauss point lands at (517.7, 114.3) -> exact center (518, 114) of Eulerian cell [504..532] x [100..128]!
    gx0, gy0, cell_g, ng = 420, 72, 28, 5
    gw = cell_g * ng
    mx0, my0, mw = 442, 94, 96
    gp_frac = [0.5 - 1.0 / (2.0 * math.sqrt(3.0)), 0.5 + 1.0 / (2.0 * math.sqrt(3.0))]
    gp_xs = [mx0 + f * mw for f in gp_frac]
    gp_ys = [my0 + f * mw for f in gp_frac]
    obs_nodes = {(504, 100), (532, 100), (504, 128), (532, 128)}

    grid_lines = []
    for i in range(ng + 1):
        x, y = gx0 + i * cell_g, gy0 + i * cell_g
        grid_lines.append(f'<line x1="{x}" y1="{gy0}" x2="{x}" y2="{gy0 + gw}" stroke="#DDE3EA" stroke-width="0.95"/>')
        grid_lines.append(f'<line x1="{gx0}" y1="{y}" x2="{gx0 + gw}" y2="{y}" stroke="#DDE3EA" stroke-width="0.95"/>')

    grid_nodes_bg, grid_nodes_obs = [], []
    for ix in range(ng + 1):
        for iy in range(ng + 1):
            nx, ny = gx0 + ix * cell_g, gy0 + iy * cell_g
            if (nx, ny) in obs_nodes:
                grid_nodes_obs.append(
                    f'<rect x="{nx - 3.4}" y="{ny - 3.4}" width="6.8" height="6.8" rx="0.9" fill="#FDF2E9" stroke="#D55E00" stroke-width="1.3"/>'
                )
            else:
                grid_nodes_bg.append(
                    f'<rect x="{nx - 2.0}" y="{ny - 2.0}" width="4.0" height="4.0" rx="0.5" fill="#FFFFFF" stroke="#B6C2CF" stroke-width="0.85"/>'
                )

    obs_px, obs_py = gp_xs[1], gp_ys[0]
    obs_arcs = [
        curved_obs(obs_px, obs_py, 509.2, 109.8, 507.2, 103.6, "#C96A24"),
        curved_obs(obs_px, obs_py, 526.8, 109.8, 528.8, 103.6, "#C96A24"),
        curved_obs(obs_px, obs_py, 509.2, 118.4, 507.2, 124.4, "#C96A24"),
        curved_obs(obs_px, obs_py, 526.8, 118.4, 528.8, 124.4, "#C96A24"),
    ]
    corners_svg = [
        f'<rect x="{cx - 4.8}" y="{cy - 4.8}" width="9.6" height="9.6" rx="1" fill="#0072B2" stroke="#FFFFFF" stroke-width="1.0"/>'
        for cx in (mx0, mx0 + mw) for cy in (my0, my0 + mw)
    ]
    gauss_svg = [
        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.8" fill="#D55E00" stroke="#FFFFFF" stroke-width="1.0"/>'
        for px in gp_xs for py in gp_ys
    ]

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 484" width="800" height="484"
     role="img" aria-labelledby="fig1-geom-title fig1-geom-desc">
  <title id="fig1-geom-title">Retained-material collision benchmark and observation space</title>
  <desc id="fig1-geom-desc">Three-panel schematic showing (a) axisymmetric collision of two annular bodies at radial interval 1.25 to 1.5 m across paired faces and gap g0, (b) a square Q4 material cell with corner DOFs and 2x2 Gauss particles observed via operator S on a passive Eulerian grid, and (c) the retained-state kick-drift-kick update and next-grid check.</desc>

  <defs>
    <linearGradient id="grad-body0" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#F3F9FD"/>
      <stop offset="100%" stop-color="#DDEEF9"/>
    </linearGradient>
    <linearGradient id="grad-body1" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#FEF6EF"/>
      <stop offset="100%" stop-color="#FCE3CE"/>
    </linearGradient>
    <linearGradient id="grad-cell" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#EDF5FA" stop-opacity="0.58"/>
      <stop offset="100%" stop-color="#D7EBF7" stop-opacity="0.42"/>
    </linearGradient>

    <marker id="arr-ink" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">
      <polygon points="0 0, 8 3, 0 6" fill="#334155"/>
    </marker>
    <marker id="arr-dim-end" markerWidth="7" markerHeight="5" refX="6.2" refY="2.5" orient="auto">
      <polygon points="0 0, 7 2.5, 0 5" fill="#475569"/>
    </marker>
    <marker id="arr-dim-start" markerWidth="7" markerHeight="5" refX="0.8" refY="2.5" orient="auto">
      <polygon points="7 0, 0 2.5, 7 5" fill="#475569"/>
    </marker>
    <marker id="arr-c1" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">
      <polygon points="0 0, 8 3, 0 6" fill="#0072B2"/>
    </marker>
    <marker id="arr-c2" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">
      <polygon points="0 0, 8 3, 0 6" fill="#D55E00"/>
    </marker>

    <clipPath id="clip-c1"><rect x="12" y="330" width="140" height="64" rx="5"/></clipPath>
    <clipPath id="clip-c2"><rect x="188" y="330" width="184" height="64" rx="5"/></clipPath>
    <clipPath id="clip-c3"><rect x="408" y="330" width="176" height="64" rx="5"/></clipPath>
    <clipPath id="clip-c4"><rect x="620" y="330" width="168" height="64" rx="5"/></clipPath>
  </defs>

  <rect width="800" height="484" fill="#FFFFFF"/>

  <g id="panel-a">
    <text x="12" y="24" font-family="{sans}" font-size="15.5" font-weight="700" fill="#1E293B">(a) Axisymmetric collision</text>

    <line x1="56" y1="226" x2="56" y2="200" stroke="#475569" stroke-width="1.2"/>
    <path d="M 50,198 L 62,193 M 50,192 L 62,187" fill="none" stroke="#475569" stroke-width="1.15"/>
    <line x1="56" y1="185" x2="56" y2="56" stroke="#475569" stroke-width="1.2" marker-end="url(#arr-dim-end)"/>
    <text x="56" y="47" text-anchor="middle" font-family="{sans}" font-size="13.5" fill="#475569"><tspan font-family="{mathf}" font-size="15" font-style="italic" fill="#1E293B">r</tspan><tspan dx="2">(m)</tspan></text>
    <line x1="52" y1="166" x2="60" y2="166" stroke="#475569" stroke-width="1.1"/>
    <line x1="52" y1="78" x2="60" y2="78" stroke="#475569" stroke-width="1.1"/>
    <text x="48" y="170.5" text-anchor="end" font-family="{sans}" font-size="12.5" fill="#475569">1.25</text>
    <text x="48" y="82.5" text-anchor="end" font-family="{sans}" font-size="12.5" fill="#475569">1.50</text>
    <line x1="62" y1="166" x2="{b0_x - 4}" y2="166" stroke="#E2E8F0" stroke-width="0.9" stroke-dasharray="2.5,2.5"/>
    <line x1="62" y1="78" x2="{b0_x - 4}" y2="78" stroke="#E2E8F0" stroke-width="0.9" stroke-dasharray="2.5,2.5"/>

    <line x1="110" y1="62" x2="178" y2="62" stroke="#0072B2" stroke-width="1.7" marker-end="url(#arr-c1)"/>
    <text x="144" y="51" text-anchor="middle" font-family="{sans}" font-size="14" font-weight="600" fill="#005A8D">+1 m/s</text>

    <line x1="330" y1="62" x2="262" y2="62" stroke="#D55E00" stroke-width="1.7" marker-end="url(#arr-c2)"/>
    <text x="296" y="51" text-anchor="middle" font-family="{sans}" font-size="14" font-weight="600" fill="#AD4900">&#x2212;1 m/s</text>

    <rect x="{b0_x}" y="{by}" width="{bw}" height="{bw}" rx="1.5" fill="url(#grad-body0)"/>
    <rect x="{b1_x}" y="{by}" width="{bw}" height="{bw}" rx="1.5" fill="url(#grad-body1)"/>
    {"".join(b_mesh)}

    <rect x="{b0_x}" y="{by}" width="{bw}" height="{bw}" rx="1.5" fill="none" stroke="#0072B2" stroke-width="1.6"/>
    <rect x="{b1_x}" y="{by}" width="{bw}" height="{bw}" rx="1.5" fill="none" stroke="#D55E00" stroke-width="1.6"/>
    <line x1="{b0_x + bw}" y1="{by}" x2="{b0_x + bw}" y2="{by + bw}" stroke="#005A8D" stroke-width="2.3"/>
    <line x1="{b1_x}" y1="{by}" x2="{b1_x}" y2="{by + bw}" stroke="#AD4900" stroke-width="2.3"/>
    {"".join(pair_svg)}

    <rect x="112" y="110" width="64" height="24" rx="3" fill="#E8F3FA" fill-opacity="0.92"/>
    <text x="144" y="127" text-anchor="middle" font-family="{sans}" font-size="14.5" font-weight="700" fill="#005A8D">Body 0</text>
    <rect x="264" y="110" width="64" height="24" rx="3" fill="#FDECE0" fill-opacity="0.92"/>
    <text x="296" y="127" text-anchor="middle" font-family="{sans}" font-size="14.5" font-weight="700" fill="#AD4900">Body 1</text>

    <line x1="194" y1="122" x2="246" y2="122" stroke="#475569" stroke-width="1.25"
          marker-start="url(#arr-dim-start)" marker-end="url(#arr-dim-end)"/>
    <text x="220" y="112" text-anchor="middle" font-family="{mathf}" font-size="15" fill="#1E293B"><tspan font-style="italic">g</tspan><tspan font-size="10.5" dy="2.8">0</tspan></text>
    <text x="220" y="183" text-anchor="middle" font-family="{sans}" font-size="12.2" fill="#64748B">paired</text>
    <text x="220" y="197" text-anchor="middle" font-family="{sans}" font-size="12.2" fill="#64748B">faces</text>

    <line x1="{b0_x}" y1="186" x2="{b0_x + bw}" y2="186" stroke="#94A3B8" stroke-width="1.0"/>
    <line x1="{b0_x}" y1="182" x2="{b0_x}" y2="190" stroke="#94A3B8" stroke-width="1.0"/>
    <line x1="{b0_x + bw}" y1="182" x2="{b0_x + bw}" y2="190" stroke="#94A3B8" stroke-width="1.0"/>
    <text x="144" y="205" text-anchor="middle" font-family="{sans}" font-size="13.2" fill="#475569"><tspan font-family="{mathf}" font-style="italic">L</tspan><tspan dx="2">=</tspan><tspan dx="2">0.25 m</tspan></text>

    <line x1="{b1_x}" y1="186" x2="{b1_x + bw}" y2="186" stroke="#94A3B8" stroke-width="1.0"/>
    <line x1="{b1_x}" y1="182" x2="{b1_x}" y2="190" stroke="#94A3B8" stroke-width="1.0"/>
    <line x1="{b1_x + bw}" y1="182" x2="{b1_x + bw}" y2="190" stroke="#94A3B8" stroke-width="1.0"/>
    <text x="296" y="205" text-anchor="middle" font-family="{sans}" font-size="13.2" fill="#475569"><tspan font-family="{mathf}" font-style="italic">L</tspan><tspan dx="2">=</tspan><tspan dx="2">0.25 m</tspan></text>

    <line x1="42" y1="226" x2="366" y2="226" stroke="#334155" stroke-width="1.3" stroke-dasharray="10,3,2,3" marker-end="url(#arr-ink)"/>
    <path d="M 80,217 C 73,217 73,235 80,235" fill="none" stroke="#64748B" stroke-width="1.15"/>
    <polygon points="82,235 77.5,232.5 78,237.5" fill="#64748B"/>
    <text x="376" y="230.5" font-family="{mathf}" font-size="15.5" font-style="italic" fill="#1E293B">z</text>
    <text x="218" y="249" text-anchor="middle" font-family="{sans}" font-size="13.2" fill="#64748B">Symmetry axis:<tspan dx="3.5" font-family="{mathf}" font-style="italic">r</tspan><tspan dx="2.5">=</tspan><tspan dx="2.5">0 (annular)</tspan></text>
  </g>

  <line x1="398" y1="16" x2="398" y2="254" stroke="#E2E8F0" stroke-width="1.0"/>

  <g id="panel-b">
    <text x="414" y="24" font-family="{sans}" font-size="15.5" font-weight="700" fill="#1E293B">(b) Material and observation spaces</text>
    <text x="490" y="56" text-anchor="middle" font-family="{sans}" font-size="13.2" fill="#64748B">Eulerian grid (observer only)</text>

    <rect x="{gx0}" y="{gy0}" width="{gw}" height="{gw}" fill="#FFFFFF"/>
    {"".join(grid_lines)}
    <rect x="{gx0}" y="{gy0}" width="{gw}" height="{gw}" fill="none" stroke="#CBD5E1" stroke-width="1.0"/>
    {"".join(grid_nodes_bg)}

    <rect x="{mx0}" y="{my0}" width="{mw}" height="{mw}" fill="url(#grad-cell)" stroke="#0072B2" stroke-width="1.9"/>

    {"".join(obs_arcs)}
    {"".join(grid_nodes_obs)}
    <text x="493" y="119" text-anchor="middle" font-family="{mathf}" font-size="13.5" font-style="italic" font-weight="700" fill="#AD4900">S</text>

    {"".join(corners_svg)}
    {"".join(gauss_svg)}

    <text x="490" y="238" text-anchor="middle" font-family="{sans}" font-size="14" font-weight="600" fill="#005A8D">Material cell (Q4)</text>

    <line x1="546" y1="94" x2="584" y2="94" stroke="#475569" stroke-width="1.05"/>
    <text x="592" y="90" font-family="{sans}" font-size="14.2" font-weight="600" fill="#1E293B">Corner DOFs</text>
    <text x="592" y="108" font-family="{mathf}" font-size="13.5" fill="#005A8D">(<tspan font-style="italic">a</tspan>,<tspan dx="1.8" font-style="italic">b</tspan>)<tspan dx="4.5" font-family="{sans}" font-size="12.5" fill="#64748B">evolving state</tspan></text>

    <line x1="539" y1="128" x2="584" y2="128" stroke="#C96A24" stroke-width="1.05" stroke-dasharray="2.5,2"/>
    <text x="592" y="131" font-family="{sans}" font-size="14.2" font-weight="600" fill="#1E293B">Grid node</text>
    <text x="592" y="148" font-family="{sans}" font-size="13" fill="#AD4900">observes via<tspan dx="3" font-family="{mathf}" font-style="italic">S</tspan></text>

    <line x1="{gp_xs[1] + 7:.1f}" y1="{gp_ys[1]:.1f}" x2="584" y2="{gp_ys[1]:.1f}" stroke="#475569" stroke-width="1.05"/>
    <text x="592" y="{gp_ys[1] + 1:.1f}" font-family="{sans}" font-size="14.2" font-weight="600" fill="#1E293B">Gauss particles</text>
    <text x="592" y="{gp_ys[1] + 18:.1f}" font-family="{sans}" font-size="13" fill="#64748B">2&#x00D7;2 sampling</text>
  </g>

  <line x1="12" y1="276" x2="788" y2="276" stroke="#CBD5E1" stroke-width="1.0"/>

  <text x="12" y="304" font-family="{sans}" font-size="15.5" font-weight="700" fill="#1E293B">(c) Retained-state update and checks</text>
  <text x="788" y="304" text-anchor="end" font-family="{sans}" font-size="13" fill="#64748B">Observer grid only; no momentum feedback (&#x00A7;4.3&#x2013;4.4)</text>

  <g id="panel-c-connectors">
    <line x1="152" y1="362" x2="186" y2="362" stroke="#334155" stroke-width="1.6" marker-end="url(#arr-ink)"/>
    <line x1="372" y1="362" x2="406" y2="362" stroke="#334155" stroke-width="1.6" marker-end="url(#arr-ink)"/>
    <line x1="584" y1="362" x2="618" y2="362" stroke="#334155" stroke-width="1.6" marker-end="url(#arr-ink)"/>
    <line x1="704" y1="394" x2="704" y2="424" stroke="#D55E00" stroke-width="1.5" marker-end="url(#arr-c2)"/>
  </g>

  <g id="panel-c-stages">
    <rect x="12" y="330" width="140" height="64" rx="5" fill="#FFFFFF"/>
    <g clip-path="url(#clip-c1)"><rect x="12" y="330" width="140" height="3.5" fill="#0072B2"/></g>
    <rect x="12" y="330" width="140" height="64" rx="5" fill="none" stroke="#CBD5E1" stroke-width="1.1"/>
    <text x="82" y="358" text-anchor="middle" font-family="{mathf}" font-size="16" fill="#1E293B">(<tspan font-style="italic">a</tspan><tspan font-style="italic" font-size="11" dy="2.8">n</tspan><tspan dy="-2.8">,</tspan><tspan dx="2.5" font-style="italic">b</tspan><tspan font-style="italic" font-size="11" dy="2.8">n</tspan><tspan dy="-2.8">)</tspan></text>
    <text x="82" y="381" text-anchor="middle" font-family="{sans}" font-size="13" fill="#64748B">material state</text>

    <rect x="188" y="330" width="184" height="64" rx="5" fill="#F8FAFC"/>
    <g clip-path="url(#clip-c2)"><rect x="188" y="330" width="184" height="3.5" fill="#475569"/></g>
    <rect x="188" y="330" width="184" height="64" rx="5" fill="none" stroke="#CBD5E1" stroke-width="1.1"/>
    <text x="280" y="356" text-anchor="middle" font-family="{sans}" font-size="14.5" font-weight="700" fill="#1E293B">Kick&#x2013;drift&#x2013;kick</text>
    <text x="280" y="380" text-anchor="middle" font-family="{mathf}" font-size="13.8" fill="#475569"><tspan font-style="italic">M</tspan><tspan font-style="italic" font-size="10" dy="2.5">c</tspan><tspan dy="-2.5">,</tspan><tspan dx="3">&#x2212;&#x2207;(</tspan><tspan font-style="italic">U</tspan><tspan font-style="italic" font-size="10" dy="2.5">h</tspan><tspan dy="-2.5" dx="2">+</tspan><tspan dx="2" font-style="italic">U</tspan><tspan font-style="italic" font-size="10" dy="2.5">c</tspan><tspan dy="-2.5">)</tspan></text>

    <rect x="408" y="330" width="176" height="64" rx="5" fill="#FFFFFF"/>
    <g clip-path="url(#clip-c3)"><rect x="408" y="330" width="176" height="3.5" fill="#009E73"/></g>
    <rect x="408" y="330" width="176" height="64" rx="5" fill="none" stroke="#CBD5E1" stroke-width="1.1"/>
    <text x="496" y="357" text-anchor="middle" font-family="{mathf}" font-size="15.5" fill="#1E293B">(<tspan font-style="italic">a</tspan><tspan font-style="italic" font-size="10.5" dy="2.8">n</tspan><tspan font-size="10.5">+1</tspan><tspan dy="-2.8">,</tspan><tspan dx="2.5" font-style="italic">b</tspan><tspan font-style="italic" font-size="10.5" dy="2.8">n</tspan><tspan font-size="10.5">+1</tspan><tspan dy="-2.8">)</tspan></text>
    <text x="496" y="381" text-anchor="middle" font-family="{mathf}" font-size="13.8" fill="#007554"><tspan font-style="italic">H</tspan><tspan font-style="italic" font-size="10" dy="2.5">h</tspan><tspan dy="-2.5" dx="3.5" font-family="{sans}" font-size="12.5" fill="#64748B">&amp;</tspan><tspan dx="3.5" font-style="italic">E</tspan><tspan font-size="9.8" dy="2.5">samp</tspan></text>

    <rect x="620" y="330" width="168" height="64" rx="5" fill="#FFFFFF"/>
    <g clip-path="url(#clip-c4)"><rect x="620" y="330" width="168" height="3.5" fill="#B55B90"/></g>
    <rect x="620" y="330" width="168" height="64" rx="5" fill="none" stroke="#CBD5E1" stroke-width="1.1"/>
    <text x="704" y="358" text-anchor="middle" font-family="{mathf}" font-size="16.5" fill="#1E293B"><tspan font-style="italic">Q</tspan><tspan font-style="italic" font-size="11" dy="2.8">n</tspan><tspan font-size="11">+1</tspan></text>
    <text x="704" y="381" text-anchor="middle" font-family="{sans}" font-size="13" fill="#64748B">reconstruction</text>

    <rect x="468" y="426" width="320" height="40" rx="5" fill="#FDF2E9" stroke="#EBAD7D" stroke-width="1.1"/>
    <text x="628" y="451" text-anchor="middle" font-family="{mathf}" font-size="14.8" fill="#1E293B"><tspan font-style="italic">y</tspan><tspan font-style="italic" font-size="10.2" dy="2.6">n</tspan><tspan font-size="10.2">+1</tspan><tspan dy="-2.6" dx="3">=</tspan><tspan dx="3" font-style="italic">S</tspan><tspan dx="1.8" font-style="italic">q</tspan><tspan font-style="italic" font-size="10.2" dy="2.6">n</tspan><tspan font-size="10.2">+1</tspan><tspan dy="-2.6" dx="7" font-family="{sans}" font-size="13.5" fill="#AD4900">&#x00B7;</tspan><tspan dx="7" font-family="{sans}" font-size="13.5" font-weight="600" fill="#AD4900">next-grid check</tspan></text>
  </g>
</svg>
'''
    _export_native_svg(svg, "fig_method_geometry", pdf_width_mm=160.0,
                       png_width_px=2400, copy_graphical_abstract=False)
    print("wrote fig_method_geometry (native SVG -> PDF/PNG)", flush=True)
    return dict(kind="schematic", source="manuscript Sections 2.1 and 4.4; no numerical field",
                gap="enlarged; not to scale", grid_role="observation of retained material dynamics")


def transfer_energy_partition():
    """Audit frozen force-free steps using an all-node map; never advance a trajectory."""
    directory = "papers/paper1_numerical_method/experiments/transfer_audit/r2"
    archive = read_json(directory + "/summary.json")
    with np.load(io.BytesIO(read_bytes(directory + "/state.snapshot.npz")), allow_pickle=False) as data:
        steps, totals = [], []
        for case in archive["trajectories"]:
            key, n = case["case"], case["n"]
            states, mass = data[key + "_full_history"], data[key + "_m"]
            rows = []
            for step, (old, new) in enumerate(zip(states[:-1], states[1:])):
                x, v, C = old
                d = (np.arange(n)[None, :] / n - x[:, None] + .5) % 1 - .5
                q = abs(d*n)
                w = np.where(q < .5, .75-q*q, np.where(q < 1.5, .5*(1.5-q)**2, 0))
                mw = mass[:, None]*w
                mg = mw.sum(axis=0)
                local = v[:, None] + C[:, None]*d
                grid = np.sum(mw*local, axis=0)/mg
                gathered = w@grid
                D = np.sum(w*d*d, axis=1)
                fitted = np.sum(w*d*grid, axis=1)/D
                if case["branch"] == "declared_pic":
                    fitted.fill(0)
                np.testing.assert_allclose(w.sum(axis=1), 1, atol=2e-14, rtol=0)
                np.testing.assert_allclose(np.sum(w*d, axis=1), 0, atol=2e-14, rtol=0)
                np.testing.assert_allclose(D, .25/n**2, atol=2e-14, rtol=0)
                np.testing.assert_allclose(gathered, new[1], atol=2e-14, rtol=0)
                np.testing.assert_allclose(fitted, new[2], atol=2e-11, rtol=0)
                kp = .5*np.dot(mass, v*v)
                kp_next = .5*np.dot(mass, new[1]*new[1])
                ka = .5*np.dot(mass, C*C*D)
                ka_next = .5*np.dot(mass, new[2]*new[2]*D)
                kg = .5*np.dot(mg, grid*grid)
                cross = np.sum(mw*v[:, None]*C[:, None]*d)
                scatter_loss = .5*np.sum(mw*(local-grid)**2)
                gather_loss = .5*np.sum(mw*(grid-gathered[:, None])**2)
                fit_loss = .5*np.sum(mw*(grid-gathered[:, None]-fitted[:, None]*d)**2)
                residuals = [kg-(kp+ka+cross-scatter_loss),
                             kp_next-(kg-gather_loss),
                             gather_loss-ka_next-fit_loss,
                             kp_next+ka_next-kp-ka-cross+scatter_loss+fit_loss]
                assert max(map(abs, residuals)) < 2e-13, (key, step, residuals)
                row = dict(case=key, step=step, time=0.125+step*case["dt"],
                           kinetic_before=kp, kinetic_after=kp_next, affine_before=ka,
                           affine_after=ka_next, grid_kinetic=kg, cross_term=cross,
                           scatter_variance=scatter_loss, gather_variance=gather_loss,
                           affine_fit_residual=fit_loss, identity_residual=max(map(abs, residuals)))
                steps.append(row); rows.append(row)
            initial_aug = rows[0]["kinetic_before"] + rows[0]["affine_before"]
            final_aug = rows[-1]["kinetic_after"] + rows[-1]["affine_after"]
            totals.append(dict(case=key, steps=len(rows), n=n, dt=case["dt"],
                branch=case["branch"], kinetic_change=rows[-1]["kinetic_after"]-rows[0]["kinetic_before"],
                affine_change=rows[-1]["affine_after"]-rows[0]["affine_before"],
                augmented_change=final_aug-initial_aug,
                scatter_variance_sum=sum(r["scatter_variance"] for r in rows),
                gather_variance_sum=sum(r["gather_variance"] for r in rows),
                affine_fit_residual_sum=sum(r["affine_fit_residual"] for r in rows),
                cross_term_sum=sum(r["cross_term"] for r in rows),
                max_identity_residual=max(r["identity_residual"] for r in rows)))
    write_csv("transfer_energy_partition_steps.csv", steps)
    write_csv("transfer_energy_partition_summary.csv", totals)
    selected = [r for r in totals if r["branch"] == "intact" and r["n"] == 32]
    selected.sort(key=lambda r: r["dt"], reverse=True)
    fig, axes = plt.subplots(1, 2, layout="constrained")
    center = [r for r in steps if r["case"] == "n32_steps64_intact"]
    t = np.array([r["time"] for r in center]) + 1/256
    axes[0].plot(t, np.cumsum([r["scatter_variance"] for r in center]), label="P2G variance")
    axes[0].plot(t, np.cumsum([r["affine_fit_residual"] for r in center]), label="G2P fit residual")
    axes[0].set(title="Cumulative transfer terms", xlabel="Time [-]", ylabel="Energy [-]")
    axes[0].legend()
    compact_axis(axes[0])
    xx = np.arange(len(selected))
    scatter = np.array([r["scatter_variance_sum"] for r in selected])
    fit = np.array([r["affine_fit_residual_sum"] for r in selected])
    axes[1].bar(xx, scatter, label="P2G variance", color="#0072B2", width=.55)
    axes[1].bar(xx, fit, bottom=scatter, label="G2P fit residual", color="#D55E00", width=.55)
    axes[1].plot(xx, [-r["augmented_change"] for r in selected], "k_", markersize=12,
                 label="Measured augmented loss", linestyle="None")
    axes[1].set_xticks(xx, [str(r["steps"]) for r in selected])
    axes[1].set(title="Fixed-space step comparison", xlabel="Transfers over the fixed window", ylabel="Energy [-]")
    axes[1].legend(fontsize=7.5)
    compact_axis(axes[1])
    save(fig, "fig_transfer_energy_partition")
    return dict(steps=len(steps), trajectories=len(totals),
                max_identity_residual=max(r["identity_residual"] for r in steps),
                central_time_family=selected,
                scope="offline all-node reconstruction of archived force-free APIC/PIC steps; no new simulation")


def replay_costs():
    rows = []
    for case, path, workload in [
        ("Identical collision", "same/execution_replay_r1.json", "40000 steps; n=4"),
        ("Contrasting collision", "heterogeneous/execution_replay_r1.json", "40000 steps; n=4"),
        ("Transfer suite", "transfer_execution_replay_r1.json", "45 states; 9 trajectories")]:
        receipt = read_json("papers/paper1_numerical_method/reproduction/core_cases/"+path)
        assert receipt["exit_code"] == 0
        rows.append(dict(case=case, workload=workload, command_wall_s=receipt["runtime_s"],
                         peak_rss_MiB=receipt["peak_rss_kib"]/1024,
                         scope="whole process; startup/compilation/output included; no speedup claim"))
    write_csv("representative_replay_costs.csv", rows)
    return dict(cases=len(rows), hardware_limit="CPU model not retained in historical receipts")


def independent_transfer_evidence():
    """Recompute every saved field; do not execute the independent experiment."""
    directory = "papers/paper1_numerical_method/experiments/transfer_audit/r2"
    manifest = read_json(directory + "/manifest.json")
    for name, expected in manifest.items():
        assert digest(read_bytes(directory + "/" + name)) == expected, name
    s = read_json(directory + "/summary.json")
    cfg = read_json(directory + "/config.json")
    assert read_json(directory + "/execution.json")["exit_code"] == 0
    assert digest(read_bytes(directory + "/source_runner.py")) == s["source_sha256"]
    data = np.load(io.BytesIO(read_bytes(directory + "/state.snapshot.npz")), allow_pickle=False)
    a, b = cfg["amplitudes"]
    def exact(X, t):
        v = cfg["mean_velocity"] + a*np.sin(2*np.pi*X) + b*np.cos(6*np.pi*X)
        dv = 2*np.pi*a*np.cos(2*np.pi*X)-6*np.pi*b*np.sin(6*np.pi*X)
        return X + t*v, v, dv/(1+t*dv)
    def weighted_norm(a, m):
        return float(np.sqrt(np.sum(m*a*a)/np.sum(m)))
    max_gap = 0.0
    for row in s["acceptance"]:
        n, phase, branch = row["n"], row["phase"], row["branch"]
        key = f"n{n}_p{str(phase).replace('.', '_')}_{branch}_"
        X, m, x, v, C = [data[key+name] for name in ("X", "m", "x", "v", "C")]
        xr, vr, Cr = exact(X, cfg["start_time"])
        intended = np.zeros_like(Cr) if branch == "declared_pic" else Cr
        distance = (np.arange(n)[None, :]/n-x[:, None]+0.5) % 1-0.5
        q = abs(distance*n)
        weights = np.where(q < 0.5, 0.75-q*q, np.where(q < 1.5, 0.5*(1.5-q)**2, 0))
        mass = m@weights
        observed = np.sum(m[:, None]*weights*(v[:, None]+C[:, None]*distance), axis=0)/mass
        promised = np.sum(m[:, None]*weights*(vr[:, None]+intended[:, None]*distance), axis=0)/mass
        np.testing.assert_allclose(observed, data[key+"actual"], atol=2e-14, rtol=0)
        np.testing.assert_allclose(promised, data[key+"declared"], atol=2e-14, rtol=0)
        delta = observed-promised
        values = dict(kinetic_relative_residual=abs(np.dot(m,v*v)-np.dot(m,vr*vr))/np.dot(m,vr*vr),
                      momentum_residual=abs(float(np.dot(m,v-vr))),
                      current_velocity_rms=weighted_norm(v-vr,m),
                      current_position_rms=weighted_norm(x-xr,m),
                      scaled_affine_state_rms=weighted_norm((C-intended)/n,m),
                      feedback_mass_rms=weighted_norm(delta,mass),
                      next_gather_velocity_rms=weighted_norm(weights@delta,m))
        for field, value in values.items():
            max_gap=max(max_gap,abs(value-row[field]))
            assert np.isclose(value,row[field],atol=2e-14,rtol=1e-10), (key,field)
        assert values["next_gather_velocity_rms"] <= values["feedback_mass_rms"]+2e-14
    field_rows = 0
    for row in s["trajectories"]:
        key = row["case"]+"_"
        X, m, fields = data[key+"X"], data[key+"m"], data[key+"full_history"]
        history = list(csv.DictReader(read_bytes(directory+"/"+row["history_file"]).decode().splitlines()))
        assert len(history)==fields.shape[0]==row["steps"]+1
        measured_v, measured_x, measured_E = [], [], []
        for i, h in enumerate(history):
            t = float(h["time"])
            xr,vr,_ = exact(X,t)
            x,v,C = fields[i]
            ev,ex = weighted_norm(v-vr,m),weighted_norm(x-xr,m)
            K0=0.5*np.dot(m,vr*vr)
            EK=(0.5*np.dot(m,v*v)-K0)/K0
            np.testing.assert_allclose([ev,ex,EK],[float(h[k]) for k in (
                "velocity_rms","position_rms","kinetic_relative_change")],atol=2e-14,rtol=1e-10)
            measured_v.append(ev);measured_x.append(ex);measured_E.append(abs(EK))
        for value, field in ((max(measured_v),"max_velocity_rms"),(max(measured_x),"max_position_rms"),
                             (max(measured_E),"max_abs_kinetic_relative_change")):
            assert np.isclose(value,row[field],atol=2e-14,rtol=1e-10), (key,field)
        field_rows += len(history)
    clean = data["n32_steps64_intact_full_history"]
    null = data["n32_steps64_affine_null_full_history"]
    m = data["n32_steps64_intact_m"]
    null_velocity_difference = max(weighted_norm(a-b,m) for a,b in zip(clean[:,1],null[:,1]))
    write_csv("independent_transfer_acceptance.csv",s["acceptance"])
    write_csv("independent_transfer_trajectories.csv",s["trajectories"])
    audit = dict(acceptance_cases=len(s["acceptance"]), trajectories=len(s["trajectories"]),
                 full_saved_state_times=field_rows, max_acceptance_recompute_difference=max_gap,
                 null_branch_full_window_velocity_difference=null_velocity_difference,
                 scientific_scope="independent implementation; constructed sensitivity; not blinded or elastic validation")
    write_csv("independent_transfer_audit.csv",[audit])
    fig, axes = plt.subplots(2,2,figsize=(11.5,8),constrained_layout=True)
    center=[r for r in s["acceptance"] if r["n"]==32 and r["phase"]==0.381]
    names=["Intact","C reset","v rotation","C null","Standard PIC"]
    xx=np.arange(5)
    for offset,(key,label,mark) in zip((-.16,0,.16), (("current_velocity_rms","Current v","o"),
                           ("feedback_mass_rms","Next P2G","s"),
                           ("next_gather_velocity_rms","Next gather","^"))):
        axes[0,0].semilogy(xx+offset,np.maximum([r[key] for r in center],1e-18),marker=mark,linestyle="None",label=label)
    axes[0,0].set_xticks(xx,names,rotation=25)
    axes[0,0].set_ylim(1e-19,2)
    axes[0,0].set(title="State visibility",ylabel="Mass-weighted RMS difference")
    # The 1e-14..1e-8 band is empty: park the key and the floor note there, clear
    # of the 1e-1..1e-3 markers above and the 1e-19 floor markers at the bottom.
    axes[0,0].text(.02,.98,r"Display floor: $10^{-18}$",transform=axes[0,0].transAxes,fontsize=7.5,
                   ha="left",va="top",
                   bbox=dict(facecolor="white",edgecolor="none",alpha=.85))
    axes[0,0].legend(fontsize=8,loc="center left",bbox_to_anchor=(.02,.46),frameon=False)
    for branch,label,style in (("intact","Intact","-"),("affine_reset","C reset once","-"),
                                ("affine_null","C null once","--"),("declared_pic","Standard PIC",":")):
        path=directory+f"/history_n32_steps64_{branch}.csv"
        hh=list(csv.DictReader(read_bytes(path).decode().splitlines()))
        axes[0,1].plot([float(h["time"]) for h in hh],[float(h["velocity_rms"]) for h in hh],style,label=label)
    axes[0,1].set(title="Autonomous trajectories",xlabel="Time [dimensionless]",ylabel="Velocity RMS error")
    axes[0,1].legend(fontsize=8)
    spatial=sorted([r for r in s["trajectories"] if r["branch"]=="intact" and r["dt"]==1/256],key=lambda r:r["n"])
    temporal=sorted([r for r in s["trajectories"] if r["branch"]=="intact" and r["n"]==32],key=lambda r:r["dt"])
    axes[1,0].loglog([r["n"] for r in spatial],[r["max_velocity_rms"] for r in spatial],"o-")
    axes[1,0].set_xticks([16,32,64],["16","32","64"])
    axes[1,0].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[1,0].set(title="Space refinement",xlabel="Grid cells",ylabel="Peak velocity RMS error")
    axes[1,1].plot([r["steps"] for r in reversed(temporal)],[r["max_velocity_rms"] for r in reversed(temporal)],"o-")
    axes[1,1].set_xticks([32,64,128],["32","64","128"])
    axes[1,1].set(title="Time refinement",xlabel="Steps over fixed interval",ylabel="Peak velocity RMS error")
    for ax in axes.flat:
        ax.grid(alpha=.25)
    save(fig,"fig_independent_transfer_audit")
    return audit


def annular_wall_evidence():
    """Completed conservative wall control: saved fields, not continuum truth."""
    candidate_names = ["annular_wall_material_kick_cycle20000/r1",
                       "annular_wall_material_kick_cycle40000/r1",
                       "annular_wall_material_kick_cycle80000/r1",
                       "annular_wall_material_space4_cycle40000/r1",
                       "annular_wall_material_space8_cycle40000/r1"]
    reference_names = {4: "annular_wall_reference_cycle4/r3",
                       8: "annular_wall_reference_cycle8/r2",
                       16: "annular_wall_reference_cycle16/r2"}
    names = candidate_names + list(reference_names.values()) + [
        "annular_wall_three_dt_audit/r1", "annular_wall_three_scale_audit/r1"]
    summaries, histories, configs, audit = {}, {}, {}, []
    for name in names:
        directory = "reports/g011/" + name
        s = read_json(directory + "/summary.json")
        config = read_json(directory + "/config.snapshot.json")
        read_json(directory + "/reference.json")
        read_bytes(directory + "/failure_boundary.md")
        source = read_bytes(directory + "/source.py")
        resolved = 0
        for path, sha in s["source_sha256"].items():
            if digest(source) == sha:
                resolved += 1
            else:
                assert source_matches(path, sha), (name, path, "source mismatch")
                resolved += 1
        if s.get("state_sha256"):
            assert digest(read_bytes(directory + "/state.snapshot.npz")) == s["state_sha256"]
        if (ROOT / directory / "execution.json").exists():
            receipt = read_json(directory + "/execution.json")
            assert receipt["exit_code"] == 0
            receipt_kind = "execution.json; exit_code=0"
        else:
            receipt = read_bytes(directory + "/execution_receipt.md").decode()
            assert ("exit code 0" in receipt.lower() or "exit_code=0" in receipt.lower())
            receipt_kind = "execution_receipt.md; exit code 0 recorded; no stdout hash claimed"
        h = read_history(directory)
        assert h and s["termination"]
        audit.append(dict(package=directory, classification=s["classification"],
                          termination=s["termination"], source_identities_matched=resolved,
                          state="declared SHA matched" if s.get("state_sha256") else "derived audit; no state declared",
                          receipt=receipt_kind, history_rows=len(h),
                          scope="read-only archive/field verification; no solver rerun"))
        summaries[name], histories[name], configs[name] = s, h, config
    for name in ("annular_wall_actual_cycle40000/r1", "annular_wall_actual_cycle80000/r1"):
        read_bytes("reports/g011/" + name + "/errata.md")
    read_bytes("reports/g011/G011_JOINT_GATE_20261008.md")
    write_csv("g011_wall_package_audit.csv", audit)

    def state(name):
        with np.load(io.BytesIO(read_bytes("reports/g011/" + name + "/state.snapshot.npz"))) as values:
            return {key: values[key] for key in values.files}

    references = {n: state(name) for n, name in reference_names.items()}
    rows, candidate_states = [], {}
    for name in candidate_names:
        s, h = summaries[name], histories[name]
        n = configs[name]["n"]
        a, ref = state(name), references[n]
        candidate_states[name] = a
        mass = ref["mass"]
        width = 2 * len(mass)
        norm = lambda value: np.sqrt(np.sum(mass[None, :, None] * value**2, axis=(1, 2)) / mass.sum())
        assert len(h) == len(a["sampled_u"]) == 1002
        np.testing.assert_allclose([float(r["time_s"]) for r in h[2:]], ref["times"][1:], rtol=1e-10, atol=1e-14)
        du = norm(a["sampled_u"][2:] - ref["sampled_states"][1:, :width].reshape(1000, -1, 2))
        dv = norm(a["sampled_b"][2:] - ref["sampled_states"][1:, width:2*width].reshape(1000, -1, 2))
        assert np.isclose(du.max(), s["max_reference_position_RMS_m"], rtol=1e-10, atol=1e-18)
        assert np.isclose(dv.max(), s["max_reference_velocity_RMS_mps"], rtol=1e-10, atol=1e-18)
        initial_energy = .5 * float(np.sum(mass[:, None] * a["initial_b"]**2))
        for r in h:
            measured = sum(float(r[key]) for key in ("kinetic_particle_J", "elastic_J", "contact_J"))
            assert np.isclose(measured, float(r["physical_energy_J"]), rtol=1e-12)
            assert np.isclose(measured / initial_energy - 1., float(r["physical_energy_relative"]), rtol=1e-7, atol=1e-13)
        sampled_peak = max(abs(float(r["physical_energy_relative"])) for r in h)
        assert sampled_peak <= s["max_physical_energy_relative"] + 1e-13
        inertial_energy = np.array([sum(float(r[k]) for k in ("kinetic_node_J","elastic_J","contact_J")) for r in h])
        particle_energy = np.array([float(r["physical_energy_J"]) for r in h])
        kinetic_measure_gap = np.array([float(r["kinetic_node_J"])-float(r["kinetic_particle_J"]) for r in h])
        energy_identity_error = float(np.max(abs((inertial_energy-particle_energy)-kinetic_measure_gap)))
        assert energy_identity_error < 1e-9
        inertial_saved_peak = float(np.max(abs(inertial_energy-initial_energy))/initial_energy)
        ref_impulse = float(histories[reference_names[n]][-1]["wall_impulse_Ns"])
        impulse_difference = abs(float(h[-1]["wall_impulse_Ns"]) - ref_impulse)
        assert np.isclose(impulse_difference, s["reference_impulse_difference_Ns"], rtol=1e-8, atol=1e-12)
        initial_sha = digest(a["initial_u"].tobytes() + a["initial_b"].tobytes() + a["reference_nodes"].tobytes())
        rows.append(dict(material_cells=n, dt_s=s["dt_s"], steps=s["steps"], endpoint_s=s["endpoint_s"],
                         saved_position_RMS_m=float(du.max()), saved_velocity_RMS_mps=float(dv.max()),
                         final_wall_impulse_difference_Ns=impulse_difference,
                         online_particle_sample_energy_peak_relative=s["max_physical_energy_relative"],
                         saved_particle_sample_energy_peak_relative=sampled_peak,
                         saved_corner_inertial_energy_peak_relative=inertial_saved_peak,
                         energy_measure_identity_error_J=energy_identity_error,
                         initial_arrays_sha256=initial_sha,
                         closure_count=s["closure_count"], release_count=s["release_count"],
                         maximum_penetration_m=s["max_penetration_m"],
                         final_rebound_mps=s["final_mean_axial_velocity_mps"],
                         kernel_runtime_s=s["runtime_s"], peak_rss_kib=s["peak_rss_kib"],
                         response_scope="1000 common 5 us output times; same-material-space FE",
                         energy_scope="raw physical_energy is particle-sampled K+U+Uc; corner-inertial K+U+Uc recomputed only at saved times",
                         source="reports/g011/" + name))
    assert len({r["initial_arrays_sha256"] for r in rows[:3]}) == 1
    write_csv("g011_wall_cycle_comparison.csv", rows)

    time_summary = summaries["annular_wall_three_dt_audit/r1"]
    for i, pair in enumerate(time_summary["pairwise"]):
        mass = references[16]["mass"]
        for key, field in (("max_position_RMS_m", "sampled_u"), ("max_velocity_RMS_mps", "sampled_b")):
            delta = candidate_states[candidate_names[i]][field][2:] - candidate_states[candidate_names[i+1]][field][2:]
            observed = np.sqrt(np.sum(mass[None, :, None]*delta**2, axis=(1, 2))/mass.sum()).max()
            assert np.isclose(observed, pair[key], rtol=1e-10, atol=1e-18)

    def interpolate_to_n16(values, n):
        coordinates = np.arange(17)*n/16
        indices = np.minimum(coordinates.astype(int), n-1)
        fraction = coordinates-indices
        result = np.empty((len(values), 17, 17, 2))
        for i, (a, x) in enumerate(zip(indices, fraction)):
            for j, (b, y) in enumerate(zip(indices, fraction)):
                result[:, i, j] = ((1-x)*(1-y)*values[:, a, b] + x*(1-y)*values[:, a+1, b]
                                   + x*y*values[:, a+1, b+1] + (1-x)*y*values[:, a, b+1])
        return result

    fields = {}
    for n, ref in references.items():
        width = 2*(n+1)**2
        fields[n] = [interpolate_to_n16(ref["sampled_states"][:, k*width:(k+1)*width].reshape(1001,n+1,n+1,2), n)
                     for k in (0, 1)]
    space_rows = []
    mass16 = references[16]["mass"].reshape(17, 17)
    for a, b in ((4, 8), (8, 16)):
        item = dict(coarse_material_cells=a, fine_material_cells=b)
        for index, key in enumerate(("max_position_RMS_m", "max_velocity_RMS_mps")):
            difference = fields[b][index]-fields[a][index]
            value = np.sqrt(np.sum(mass16[None,:,:,None]*difference**2, axis=(1,2,3))/mass16.sum()).max()
            expected = summaries["annular_wall_three_scale_audit/r1"]["pairwise_FE"][f"{a}_{b}"][key]
            assert np.isclose(value, expected, rtol=1e-10, atol=1e-18)
            item[key] = float(value)
        item["scope"] = "FE sensitivity on common n16 mass measure; not continuum error or candidate formal order"
        space_rows.append(item)
    write_csv("g011_wall_reference_sensitivity.csv", space_rows)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    h = histories[candidate_names[1]]
    axes[0,0].plot([float(r["time_s"])*1e3 for r in h], [float(r["accepted_gap_min_m"])*1e3 for r in h])
    axes[0,0].axhline(0, color=".5", linestyle=":")
    axes[0,0].set(xlabel="Time [ms]", ylabel="Minimum signed gap [mm]", title="Complete wall cycle")
    dt = [r["dt_s"]*1e6 for r in rows[:3]]
    axes[0,1].loglog(dt, [r["saved_velocity_RMS_mps"] for r in rows[:3]], "o-")
    axes[0,1].set(xlabel="Time step [μs]", ylabel="Velocity RMS difference [m/s]", title="Temporal response")
    axes[1,0].semilogy(dt, [r["online_particle_sample_energy_peak_relative"] for r in rows[:3]], "o-", label="Particle-sampled, all steps")
    axes[1,0].semilogy(dt, [r["saved_particle_sample_energy_peak_relative"] for r in rows[:3]], "x--", label="Particle-sampled, saved")
    axes[1,0].semilogy(dt, [r["saved_corner_inertial_energy_peak_relative"] for r in rows[:3]], "s-", label="Inertial, saved")
    axes[1,0].legend(frameon=False, fontsize=8)
    axes[1,0].set(xlabel="Time step [μs]", ylabel="Maximum relative energy drift [-]", title="Energy measures")
    axes[1,1].plot([0,1], [1e4*r["max_velocity_RMS_mps"] for r in space_rows], "o-")
    axes[1,1].set_xticks([0,1], ["4 to 8", "8 to 16"])
    axes[1,1].set(xlabel="FE interval pair", ylabel="Velocity RMS difference [$10^{-4}$ m/s]", title="Reference sensitivity")
    for ax in (axes[0,1], axes[1,0]):
        ax.set_xticks([.0625,.125,.25], ["0.0625", "0.125", "0.25"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    for ax in axes.flat:
        ax.grid(alpha=.25, which="both")
    save(fig, "fig_annular_wall_cycle")
    return dict(packages=len(audit), cases=len(rows),
                time_field_ratio_position=time_summary["adjacent_ratio_position"],
                time_field_ratio_velocity=time_summary["adjacent_ratio_velocity"],
                saved_corner_energy_peaks=[r["saved_corner_inertial_energy_peak_relative"] for r in rows[:3]],
                independent_recompute="saved candidate/FE fields, time pairs, FE spatial pairs, energy identities and final impulse",
                limitations="raw online peak uses particle K; inertial corner energy recomputed at saved times only; same-space FE is not continuum truth; four test-side replacements")


def complete_state_evidence():
    """Audit completed adapter archives and recompute measurements without a solver."""
    names = [
        "staggered_wave_full_period/r1", "material_observation/r1",
        "material_kernel_bridge/r1", "literal_acceptance_bridge/r1",
        "material_substep/r3", "material_substep_extended_dt05/r1",
        "material_substep_extended_dt025/r1", "material_substep_extended_dt0125/r1",
        "material_substep_space192/r1", "material_substep_space256/r1",
        "material_substep_space_joint/r1", "material_substep_joint_audit/r1",
        "material_substep_full_cycle/r1", "free_annulus_adapter/r2",
        "free_annulus_adapter_dt0625/r1", "free_annulus_adapter_dt03125/r1",
        "free_annulus_joint_audit/r1", "background_observation_audit/r1",
        "radial_coupled_joint_audit/r1", "rod_wall_joint_audit/r1",
        "rod_finite_reference_audit/r1", "rod_p4_dispersion/r1", "rod_causal_kernel/r1",
    ]
    data, histories, audit = {}, {}, []
    upstream_archives = {
        ("rod_finite_reference_audit/r1", "reports/g011/rod_finite_reference_spec.md"):
            "reports/g011/rod_finite_reference128/r1/source_3.md",
    }
    for name in names:
        directory = "reports/g011/" + name
        s = read_json(directory + "/summary.json")
        read_json(directory + "/config.snapshot.json")
        receipt = read_json(directory + "/execution.json")
        read_bytes(directory + "/failure_boundary.md")
        h = read_history(directory)
        archives = {digest(read_bytes(str(p.relative_to(ROOT))))
                    for p in sorted((ROOT / directory).glob("source_*")) if p.is_file()}
        upstream_used = []
        for path, sha in s["source_sha256"].items():
            if sha in archives:
                continue
            if source_matches(path, sha):
                continue
            archive = upstream_archives.get((name, path))
            assert archive and digest(read_bytes(archive)) == sha, (name, path, "unresolved identity")
            upstream_used.append(archive)
        state_status = "not declared; derived audit"
        if s.get("state_sha256"):
            assert digest(read_bytes(directory + "/state.snapshot.npz")) == s["state_sha256"]
            state_status = "declared SHA matched"
        log_status = "receipt has no stdout path; not independently located"
        if receipt.get("stdout_location") and (ROOT / receipt["stdout_location"]).is_file():
            log_sha = digest(read_bytes(receipt["stdout_location"]))
            if receipt.get("stdout_sha256"):
                assert log_sha == receipt["stdout_sha256"]
                log_status = "stdout SHA matched"
            else:
                log_status = "stdout read and hashed; receipt has no declared stdout SHA"
        elif receipt.get("stdout_location"):
            log_status = "no archived stdout file: " + receipt["stdout_location"]
        assert h and s["termination"] and "exit_code" in receipt
        audit.append(dict(package=directory, classification=s["classification"],
                          termination=s["termination"], execution_exit=receipt["exit_code"],
                          source_status="matched", upstream_source_archive="; ".join(upstream_used), state=state_status,
                          stdout=log_status, history_rows=len(h),
                          scope="archive verification and measurement recomputation; no numerical rerun"))
        data[name], histories[name] = s, h
    write_csv("g011_complete_state_package_audit.csv", audit)

    wave = []
    for item in data["staggered_wave_full_period/r1"]["metrics"]:
        h = [r for r in histories["staggered_wave_full_period/r1"] if r["setting"] == item["setting"]]
        for key, expected in item["maxima"].items():
            assert np.isclose(max(abs(float(r[key])) for r in h), expected, rtol=1e-10, atol=1e-16)
        wave.append(dict(setting=item["setting"], cells=item["cells"], dt_s=item["dt_s"],
                         endpoint_s=2., **item["maxima"], runtime_s=item["runtime_s"],
                         source="reports/g011/staggered_wave_full_period/r1"))
    write_csv("g011_smooth_full_period.csv", wave)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    space = [r for r in wave if r["dt_s"] == .00025]
    for key, label in (("position", "Displacement"), ("velocity", "Velocity")):
        axes[0].loglog([r["cells"] for r in space], [r[key] for r in space], "o-", label=label)
    for key, label in (("physical_energy", "Reconstructed / exact"), ("node_energy", "Nodal / initial")):
        axes[1].loglog([r["cells"] for r in space], [r[key] for r in space], "o-", label=label)
    time = sorted((r for r in wave if r["cells"] == 64), key=lambda r: r["dt_s"])
    axes[2].loglog([r["dt_s"]*1000 for r in time], [r["time_v"] for r in time], "o-")
    axes[0].set(xlabel="Material intervals", ylabel="Normalized RMS [-]", title="Spatial response")
    axes[1].set(xlabel="Material intervals", ylabel="Relative energy deviation [-]", title="Energy measures")
    axes[2].set(xlabel="Time step [ms]", ylabel="Normalized velocity error", title="Temporal response")
    for ax in axes[:2]:
        ax.set_xticks([16, 32, 64], ["16", "32", "64"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[2].set_xticks([.25, .5, 1], ["0.25", "0.5", "1"])
    axes[2].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    for ax in axes:
        ax.grid(alpha=.25, which="both")
    for ax in axes[:2]:
        ax.legend(frameon=False, fontsize=8)
    save(fig, "fig_smooth_full_period")

    spatial = data["material_substep_space_joint/r1"]["records"]
    with np.load(io.BytesIO(read_bytes("reports/g011/material_substep_space_joint/r1/state.snapshot.npz"))) as state:
        for r in spatial:
            for key, field in (("maximum_fixed_position_RMS_m", "u"), ("maximum_fixed_velocity_RMS_mps", "v")):
                prefix = "n" + str(r["material_cells"])
                delta = state[prefix + "_" + field] - state[prefix + "_reference_" + field]
                observed = np.sqrt(np.sum(state["weights"] * delta**2, axis=1)).max()
                assert np.isclose(observed, r[key], rtol=1e-10, atol=1e-16)
    write_csv("g011_material_space_refinement.csv", spatial)
    write_csv("g011_material_time_refinement.csv", data["material_substep_joint_audit/r1"]["records"])

    full = histories["material_substep_full_cycle/r1"]
    with np.load(io.BytesIO(read_bytes("reports/g011/material_substep_full_cycle/r1/state.snapshot.npz"))) as state:
        initial_u = np.r_[0., state["initial_a"][1:]]
        assert np.all(state["initial_b"] == 0.)
    cells = len(initial_u) - 1
    xi, weights = np.polynomial.legendre.leggauss(24)
    fraction = (xi + 1.) / 2.
    radius = (np.arange(cells)[:, None] + fraction) / cells
    u = initial_u[:-1, None] * (1. - fraction) + initial_u[1:, None] * fraction
    frr = 1. + cells * np.diff(initial_u)[:, None]
    ftheta = 1. + u / radius
    log_j = np.log(frr * ftheta)
    psi = 210e9 * ((frr**2 + ftheta**2 - 2. - 2.*log_j) / (2.*2.6)
                  + .5*.3/(1.3*.4)*log_j**2)
    initial_energy_gauss24 = float(np.sum(np.pi / cells * radius * weights * psi))
    full_rows = []
    for branch in ("candidate", "grid_node"):
        h = [r for r in full if r["branch"] == branch]
        e0 = initial_energy_gauss24
        for r in h:
            assert np.isclose(float(r["K_trans_J"]) + float(r["U_independent_J"]), float(r["E_phys_J"]), rtol=1e-12)
            assert np.isclose(float(r["E_phys_J"]) / e0 - 1, float(r["physical_energy_relative"]), rtol=1e-8, atol=1e-13)
        row = dict(branch=branch, last_accepted_step=int(h[-1]["step"]),
                   accepted_endpoint_s=float(h[-1]["time_s"]),
                   max_displacement_RMS_m=max(float(r["displacement_RMS_m"]) for r in h),
                   max_velocity_RMS_mps=max(float(r["velocity_RMS_mps"]) for r in h),
                   max_physical_energy_relative=max(abs(float(r["physical_energy_relative"])) for r in h),
                   initial_energy_gauss24_J=e0,
                   initial_particle_energy_difference_J=float(h[0]["E_phys_J"])-e0,
                   endpoint_physical_energy_relative=float(h[-1]["physical_energy_relative"]),
                   max_strong_traction=(max(abs(float(r["candidate_strong_outer_traction_normalized"])) for r in h)
                                        if branch == "candidate" else "not measured"),
                   termination=data["material_substep_full_cycle/r1"]["branch_termination"][branch],
                   comparison="unequal accepted endpoints; no speedup or endpoint ratio",
                   source="reports/g011/material_substep_full_cycle/r1")
        full_rows.append(row)
    write_csv("g011_material_full_cycle.csv", full_rows)

    annulus = data["free_annulus_joint_audit/r1"]["records"]
    for r, name in zip(annulus, ("free_annulus_adapter/r2", "free_annulus_adapter_dt0625/r1", "free_annulus_adapter_dt03125/r1")):
        h = histories[name]
        assert len(h) == 17
        for field, target in (("velocity_RMS_mps", "max_velocity_RMS_mps"),
                              ("position_RMS_m", "max_position_RMS_m"),
                              ("physical_energy_relative", "maximum_physical_energy_relative")):
            assert np.isclose(max(abs(float(x[field])) for x in h), r[target], rtol=1e-10, atol=1e-16)
    write_csv("g011_free_annulus_time_comparison.csv", annulus)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), layout="constrained")
    axes[0].loglog([r["material_cells"] for r in spatial], [r["maximum_fixed_velocity_RMS_mps"] for r in spatial], "o-")
    axes[0].set(xlabel="Material intervals", ylabel="Velocity RMS [m/s]", title="Spatial response")
    axes[0].set_xticks([128, 192, 256], ["128", "192", "256"])
    axes[0].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    h = [r for r in full if r["branch"] == "candidate"]
    axes[1].plot([float(r["time_s"])*1e6 for r in h],
                 [1e3*float(r["velocity_RMS_mps"]) for r in h])
    axes[1].set(xlabel="Time [μs]",
                ylabel=r"Velocity RMS [$10^{-3}$ m/s]",
                title="Full-period response")
    axes[2].plot([float(r["time_s"])*1e6 for r in h],
                 [1e3*100*float(r["physical_energy_relative"]) for r in h])
    axes[2].set(xlabel="Time [μs]",
                ylabel=r"Energy drift [$10^{-3}$%]",
                title="Energy history")
    for ax in axes:
        ax.grid(alpha=.25, which="both")
    save(fig, "fig_complete_material_state")
    return dict(packages=len(audit), upstream_source_archives=[r for r in audit if r["upstream_source_archive"]],
                full_cycle=full_rows, reference="empirical sensitivity, not exact continuum bound",
                adapter="actual substep with replaced spatial force, G2P/acceptance and final kick",
                contact_validation=False)


def g011_evidence():
    """Fixed completed packages; archive audit and postprocessing, no solver calls."""
    names = ["material_wave/r1", "staggered_wave/r1", "nonuniform_time_.00025/r1", "nonuniform_space8/r1",
             "nonuniform_fixed_measure/r1", "nonuniform_load_audit/r1", "moving_state/r1",
             "release_jump_audit/r1", "release_integral/r2", "release_integral_oracle/r1",
             "material_release_passage/r1", "p1_material24/r1", "p1_material48/r1",
             "p1_material96/r1", "staggered48/r1", "staggered96/r1", "staggered192/r1",
             "staggered192_dt5/r1", "staggered192_dt2p5/r1"]
    data, histories, audit, controls = {}, {}, [], []
    for name in names:
        directory = "reports/g011/" + name
        s = read_json(directory + "/summary.json")
        config = read_json(directory + "/config.snapshot.json")
        receipt = read_json(directory + "/execution.json")
        read_bytes(directory + "/failure_boundary.md")
        h = read_history(directory)
        archived = {digest(read_bytes(str(p.relative_to(ROOT))))
                    for p in sorted((ROOT / directory).glob("source_*")) if p.is_file()}
        missing = [p for p, sha in s["source_sha256"].items() if sha not in archived]
        assert not missing, (directory, missing)
        state_status = "not_declared; derived/static audit"
        if s.get("state_sha256"):
            assert digest(read_bytes(directory + "/state.snapshot.npz")) == s["state_sha256"]
            state_status = "declared SHA matched"
        assert s.get("termination") and h
        audit.append(dict(package=directory, classification=s["classification"],
                          termination=s["termination"], execution_exit=receipt.get("exit_code"),
                          source_archives=len(s["source_sha256"]), state=state_status,
                          history_rows=len(h), scope="artifact identity; not numerical rerun"))
        data[name] = s
        histories[name] = h
    write_csv("g011_package_audit.csv", audit)

    smooth = data["material_wave/r1"]["metrics"]
    for item in smooth:
        h = [r for r in histories["material_wave/r1"] if r["setting"] == item["setting"]]
        for key, expected in item["maxima"].items():
            observed = max(abs(float(r[key])) for r in h)
            assert np.isclose(observed, expected, rtol=1e-10, atol=1e-16), (key, observed, expected)
        controls.append(dict(case="smooth_material_wave", setting=item["setting"],
                             cells=item["cells"], dt_s=item["dt_s"], endpoint_s=.5,
                             position_scaled=item["maxima"]["point_u"],
                             velocity_scaled=item["maxima"]["point_v"],
                             initial_projection_scaled=item["initial_projection_error"],
                             temporal_velocity_scaled=item["maxima"]["time_v"],
                             energy_balance=item["maxima"]["energy"],
                             runtime_s=item["runtime_s"],
                             metric_scope="maximum in sampled time; 257 fixed points",
                             source="reports/g011/material_wave/r1"))
    fixed = data["nonuniform_fixed_measure/r1"]["metrics"]
    for item, name in zip(fixed, ["nonuniform_time_.00025/r1", "nonuniform_space8/r1"]):
        controls.append(dict(case="axisymmetric_forced_MMS", setting=f"n{item['cells']}_endpoint",
                             cells=item["cells"], dt_s=.00025, endpoint_s=.1,
                             position_scaled=item["position_scaled"], velocity_scaled=item["velocity_scaled"],
                             initial_projection_scaled=item["initial_projection_scaled"],
                             temporal_velocity_scaled="", energy_balance=data[name]["maxima"]["energy_balance"],
                             runtime_s=data[name]["runtime_s"], metric_scope="fixed-quadrature endpoint only",
                             source="reports/g011/" + name))
    staggered_wave = data["staggered_wave/r1"]["metrics"]
    wave_rows = []
    for item in staggered_wave:
        wh = [r for r in histories["staggered_wave/r1"] if r["setting"] == item["setting"]]
        assert len(wh) == 2*(item["steps"]+1)
        for key, expected in item["maxima"].items():
            assert np.isclose(max(abs(float(r[key])) for r in wh), expected, rtol=1e-10, atol=1e-16)
        physical_ref = .003**2/2 + .01**2/4
        physical_error = max(abs((float(r["kinetic_reconstructed_J"])+float(r["elastic_J"])
                                  -physical_ref)/physical_ref) for r in wh)
        assert abs(physical_error-item["maxima"]["physical_energy"]) < 1e-12
        controls.append(dict(case="staggered_two_body_smooth_wave", setting=item["setting"],
                             cells=item["cells"], dt_s=item["dt_s"], endpoint_s=.5,
                             position_scaled=item["maxima"]["position"],
                             velocity_scaled=item["maxima"]["velocity"],
                             initial_projection_scaled="",
                             temporal_velocity_scaled=item["maxima"]["time_v"],
                             energy_balance="",
                             runtime_s=item["runtime_s"],
                             metric_scope="maximum in sampled time; 257 points; two uncoupled bodies; energy vs analytic total",
                             source="reports/g011/staggered_wave/r1"))
        wave_rows.append(dict(setting=item["setting"], cells=item["cells"], dt_s=item["dt_s"],
                              position_error=item["maxima"]["position"], velocity_error=item["maxima"]["velocity"],
                              physical_energy_error=item["maxima"]["physical_energy"],
                              node_energy_error=item["maxima"]["node_energy"],
                              momentum_error=item["maxima"]["momentum"],
                              temporal_velocity_error=item["maxima"]["time_v"],
                              initial_physical_energy_error=item["initial_physical_energy_error"],
                              physical_energy_reference="analytic continuum total; includes initial representation error",
                              node_energy_reference="initial discrete node total",
                              frequency_error=item["frequency_error"], runtime_s=item["runtime_s"],
                              classification=data["staggered_wave/r1"]["classification"],
                              source="reports/g011/staggered_wave/r1"))
    write_csv("g011_control_refinement.csv", controls)
    write_csv("g011_staggered_wave.csv", wave_rows)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    space = smooth[:3]
    axes[0].loglog([x["cells"] for x in space], [x["maxima"]["point_v"] for x in space], "o-", label="Max velocity error")
    axes[0].loglog([x["cells"] for x in space], [x["initial_projection_error"] for x in space], "x--", label="Initial projection")
    axes[0].set(xlabel="Material intervals", ylabel="Scaled point RMS [-]", title="Smooth wave: initial-error floor")
    time = sorted(smooth[2:], key=lambda r: r["dt_s"])
    axes[1].loglog([x["dt_s"] for x in time], [x["maxima"]["time_v"] for x in time], "o-")
    axes[1].set(xlabel="dt [s]; 32 cells", ylabel="Scaled velocity difference [-]", title="Against exact semidiscrete solution")
    for key, label in [("position_scaled", "Position"), ("velocity_scaled", "Velocity")]:
        axes[2].loglog([x["cells"] for x in fixed], [x[key] for x in fixed], "o-", label=label)
    axes[2].set(xlabel="Material intervals", ylabel="Scaled endpoint RMS [-]", title="Forced axisymmetric MMS: two levels")
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(alpha=.25, which="both")
    save(fig, "fig_g011_control_refinement")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    space_wave = [x for x in staggered_wave if x["dt_s"] == .00025]
    axes[0].loglog([x["cells"] for x in space_wave], [x["maxima"]["position"] for x in space_wave], "o-", label="Position")
    axes[0].loglog([x["cells"] for x in space_wave], [x["maxima"]["velocity"] for x in space_wave], "s-", label="Velocity")
    axes[0].axhline(.01, color=".5", linestyle=":", label="Response tolerance")
    axes[0].set(xlabel="Material cells; dt=0.00025 s", ylabel="Normalized RMS [-]", title="Two independent bodies")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].loglog([x["cells"] for x in space_wave], [x["maxima"]["physical_energy"] for x in space_wave], "o-", label="Physical vs analytic total")
    axes[1].loglog([x["cells"] for x in space_wave], [x["maxima"]["node_energy"] for x in space_wave], "s-", label="Nodal / initial total")
    axes[1].axhline(.01, color=".5", linestyle=":", label="Energy tolerance")
    axes[1].set(xlabel="Material cells; dt=0.00025 s", ylabel="Relative deviation [-]", title="Energy references differ")
    axes[1].legend(frameon=False, fontsize=8)
    time_wave = sorted([x for x in staggered_wave if x["cells"] == 64], key=lambda x: x["dt_s"])
    axes[2].loglog([x["dt_s"] for x in time_wave], [x["maxima"]["time_v"] for x in time_wave], "o-")
    axes[2].set(xlabel="dt [s]; 64 cells", ylabel="Temporal velocity error [-]", title="Temporal discretization error")
    for ax in axes:
        ax.grid(alpha=.25, which="both")
    save(fig, "fig_g011_staggered_wave")

    release_rows = []
    release_names = [n for n in names if n.startswith("p1_material") or n in {
        "staggered48/r1", "staggered96/r1", "staggered192/r1",
        "staggered192_dt5/r1", "staggered192_dt2p5/r1"}]
    for name in release_names:
        s, h = data[name], histories[name]
        is_staggered = name.startswith("staggered")
        for key in ("point_u", "point_v", "time_v", "momentum"):
            assert np.isclose(max(abs(float(r[key])) for r in h), s["maxima"][key], rtol=1e-10, atol=1e-16)
        if is_staggered:
            initial = s["initial_U_J"]
            energy = max(abs(float(r["E_physical_J"])/initial - 1) for r in h)
            node = max(abs(float(r["E_node_J"])/initial - 1) for r in h)
            # Kinetic measures checked from separate columns, independent of summary.
            gap_residual = max(abs(float(r["T_node_J"])-float(r["T_reconstructed_J"])
                                   -float(r["kinetic_measure_difference_J"])) / initial for r in h)
            assert gap_residual < 1e-12
            assert abs(energy-s["maxima"]["physical_energy"]) < 1e-12
        else:
            initial = s["initial_energy_J"]
            energy = max(abs((float(r["kinetic_J"])+float(r["elastic_J"]))/initial - 1) for r in h)
            node = ""
            assert abs(energy-s["maxima"]["energy"]) < 1e-12
        release_rows.append(dict(scheme="lumped_P1" if is_staggered else "consistent_P1",
                                 cells=s["cells"], dofs=s["dofs"], dt_s=s["dt_s"], endpoint_s=2e-6,
                                 max_point_position_um=s["maxima"]["point_u"]*1e6,
                                 max_point_velocity_mps=s["maxima"]["point_v"],
                                 max_time_velocity_mps=s["maxima"]["time_v"],
                                 reconstructed_energy_relative=energy, node_energy_relative=node,
                                 energy_gate=.01 if is_staggered else 1e-8,
                                 runtime_s=s["runtime_s"], peak_rss_kb=s["peak_rss_kb"],
                                 classification=s["classification"], source="reports/g011/" + name))
    write_csv("g011_mass_response.csv", release_rows)
    pairing = []
    for cells in (48, 96):
        left = "reports/g011/p1_material" + str(cells) + "/r1"
        right = "reports/g011/staggered" + str(cells) + "/r1"
        with np.load(io.BytesIO(read_bytes(left + "/state.snapshot.npz")), allow_pickle=False) as a, \
             np.load(io.BytesIO(read_bytes(right + "/state.snapshot.npz")), allow_pickle=False) as b:
            checks = {
                "stiffness_max_abs_difference": float(np.max(abs(a["K"]-b["K"]))),
                "reconstruction_mass_max_abs_difference": float(np.max(abs(a["M"]-b["M_reconstructed"]))),
                "initial_displacement_max_abs_difference": float(np.max(abs(a["initial_a"]-b["initial_a"]))),
                "initial_velocity_max_abs_difference": float(np.max(abs(a["initial_b"]-b["initial_b"]))),
                "nodes_max_abs_difference": float(np.max(abs(a["nodes"]-b["nodes"]))),
                "time_max_abs_difference": float(np.max(abs(a["time"]-b["time"]))),
            }
            assert all(value == 0. for value in checks.values()), (cells, checks)
            mass_residual = float(np.max(abs(a["M"].sum(axis=1)-b["mass"]))/np.max(abs(b["mass"])))
            assert mass_residual < 1e-12
        ca, cb = read_json(left + "/config.snapshot.json"), read_json(right + "/config.snapshot.json")
        for key in ("L", "rho", "E", "strain", "dt_s", "steps", "endpoint_s", "area_m2",
                    "point_u_gate_m", "point_v_gate_mps"):
            assert ca[key] == cb[key], (cells, key)
        pairing.append(dict(cells=cells, velocity_dofs=cells+1, **checks,
                            lumped_mass_row_sum_relative=mass_residual,
                            source_consistent=left, source_lumped=right,
                            scope="same P1 state and stiffness; different dynamics mass and energy gate"))
    write_csv("g011_baseline_pairing.csv", pairing)
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 7), layout="constrained")
    for scheme, label in [("consistent_P1", "Consistent P1"), ("lumped_P1", "Lumped P1")]:
        rs = [r for r in release_rows if r["scheme"] == scheme and r["dt_s"] == 1.25e-9]
        for ax, key in [(axes[0, 0], "max_point_velocity_mps"), (axes[0, 1], "max_point_position_um")]:
            ax.loglog([r["cells"] for r in rs], [r[key] for r in rs], "o-", label=label)
    axes[0, 0].axhline(.1, color=".5", linestyle=":", label="Response tolerance")
    axes[0, 1].axhline(.1, color=".5", linestyle=":")
    axes[0, 0].set(xlabel="Cells", ylabel="Max eight-point RMS [m/s]", title="Pre-front velocity")
    axes[0, 1].set(xlabel="Cells", ylabel="Max eight-point RMS [um]", title="Pre-front displacement")
    for ax in axes[0]:
        ax.set_xticks([24, 48, 96, 192], ["24", "48", "96", "192"])
        ax.tick_params(axis="x", which="minor", labelbottom=False)
    rs = [r for r in release_rows if r["scheme"] == "lumped_P1" and r["dt_s"] == 1.25e-9]
    for key, label in [("reconstructed_energy_relative", "Reconstructed"), ("node_energy_relative", "Nodal")]:
        axes[1, 0].semilogy([r["cells"] for r in rs], [r[key] for r in rs], "o-", label=label)
    axes[1, 0].set(xlabel="Cells", ylabel="Max relative change [-]", title="Energy measures")
    rs = sorted([r for r in release_rows if r["scheme"] == "lumped_P1" and r["cells"] == 192], key=lambda r:r["dt_s"])
    axes[1, 1].loglog([r["dt_s"]*1e9 for r in rs], [r["max_time_velocity_mps"] for r in rs], "o-")
    axes[1, 1].set(xlabel="Time step [ns]", ylabel="Temporal velocity RMS [m/s]", title="Temporal response")
    for ax in axes.flat:
        ax.grid(alpha=.25, which="both")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].legend(frameon=False, fontsize=8)
    axes[1,1].set_xticks([1.25,2.5,5],["1.25","2.5","5"])
    axes[1,1].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    save(fig, "fig_g011_mass_response")

    integral = data["release_integral/r2"]["metrics"]
    bound = data["release_jump_audit/r1"]
    h = histories["material_release_passage/r1"]
    norms = [dict(cells=r["cells"], endpoint_s=4e-6, dt_s=r["dt"],
                  point_velocity_time_L2_mps=r["point_velocity_time_L2"],
                  temporal_error_time_L2_mps=r["temporal_error_time_L2"],
                  sampled_max_point_velocity_mps=r["maxima"]["point_v"],
                  continuous_supremum_lower_bound_mps=bound["continuous_time_supremum_lower_bound"],
                  runtime_s=r["runtime_s"], classification=r["classification"],
                  source="reports/g011/release_integral/r2") for r in integral]
    write_csv("g011_release_norms.csv", norms)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    axes[0].plot([float(r["time_s"])*1e6 for r in h], [float(r["point_v"]) for r in h], label="RMS (512 cells)")
    axes[0].axvline(bound["arrival_s"]*1e6, color=".5", linestyle=":", label="Exact arrival")
    axes[0].axhline(bound["continuous_time_supremum_lower_bound"], color="#D55E00", linestyle="--", label="Lower bound")
    axes[0].set(xlabel="Time [us]", ylabel="Eight-point velocity error [m/s]", title="Wavefront passage")
    for key, label in [("point_velocity_time_L2_mps", "Analytic target"), ("temporal_error_time_L2_mps", "Time component")]:
        axes[1].loglog([r["cells"] for r in norms], [r[key] for r in norms], "o-", label=label)
    axes[1].set(xlabel="Material intervals", ylabel="Time-integral RMS error [m/s]", title="Time-integral norm")
    for ax in axes:
        ax.grid(alpha=.25, which="both")
        ax.legend(frameon=False, fontsize=8)
    axes[0].legend(frameon=False, fontsize=7, loc="upper left",
                   bbox_to_anchor=(.015, .90), handlelength=1.4)
    axes[1].set_xticks([128,256,512],["128","256","512"])
    axes[1].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    save(fig, "fig_g011_release_norms")
    return dict(packages=len(audit), source_identity_failures=0, pairing_rows=len(pairing), control_rows=len(controls),
                release_rows=len(release_rows), histories_rechecked="B-spline smooth wave, staggered two-body wave and P1 energy/response maxima",
                scope="selected early packages; G-011 completed under bounded research conditions; production HOLD")


def axis_annulus_evidence():
    """Audit a fixed second batch; derive measurements without executing sources."""
    names = ["relative_geometry/r1", "staggered_annulus32/r1",
             "staggered_annulus32_relative/r1", "staggered_annulus64_relative/r1",
             "staggered_annulus128_relative/r1", "staggered_annulus64_time/r1",
             "annulus_response_audit/r1", "annulus_tangent/r1", "annulus_tangent128/r1",
             "linear_causal_annulus/r1", "corner_axis8/r1", "corner_axis16/r1",
             "corner_axis32/r1", "corner_axis32_time/r1", "axis_measure_audit/r2",
             "axis_joint_audit/r1", "q2_contract/r1", "q2_annulus32/r1"]
    data, histories, audit, archive_index = {}, {}, [], {}
    for name in names:
        directory = "reports/g011/" + name
        for p in sorted((ROOT / directory).glob("source_*")):
            if p.is_file():
                relative = str(p.relative_to(ROOT))
                archive_index[digest(read_bytes(relative))] = relative
    for name in names:
        directory = "reports/g011/" + name
        s = read_json(directory + "/summary.json")
        read_json(directory + "/config.snapshot.json")
        receipt = read_json(directory + "/execution.json")
        read_bytes(directory + "/failure_boundary.md")
        for optional in ("reference.json", "reference_scope_errata.md", "command.txt"):
            if (ROOT / directory / optional).exists():
                read_bytes(directory + "/" + optional)
        h = read_history(directory)
        dependency_paths = []
        for relative, sha in s["source_sha256"].items():
            if sha in archive_index:
                continue
            # Derived audits can refer to immutable upstream artifacts. Source
            # dependencies must resolve to a frozen archive in this batch.
            if relative.startswith("reports/") and not relative.endswith(".md"):
                assert source_matches(relative, sha), relative
                dependency_paths.append(relative)
            else:
                raise AssertionError(("missing frozen source archive", relative, sha))
        state_status = "not_declared; derived audit"
        if s.get("state_sha256"):
            assert digest(read_bytes(directory + "/state.snapshot.npz")) == s["state_sha256"]
            state_status = "declared SHA matched"
        if receipt.get("stdout_sha256"):
            assert digest(read_bytes(receipt["stdout_location"])) == receipt["stdout_sha256"]
        assert s.get("termination") and h and receipt.get("exit_code") in (0, 1)
        if receipt["exit_code"] == 1:
            assert name in ("corner_axis8/r1", "staggered_annulus32/r1", "staggered_annulus32_relative/r1")
            assert s["classification"] == "negative_screen"
        audit.append(dict(package=directory, classification=s["classification"],
                          termination=s["termination"], execution_exit=receipt["exit_code"],
                          source_identities=len(s["source_sha256"]),
                          referenced_artifacts=len(dependency_paths),
                          state=state_status,
                          history_rows=len(h), scope="artifact identity; no numerical rerun"))
        data[name], histories[name] = s, h
    write_csv("g011_axis_annulus_package_audit.csv", audit)

    measure = data["axis_measure_audit/r2"]
    mh = histories["axis_measure_audit/r2"]
    axis_rows = []
    for name in ["corner_axis8/r1", "corner_axis16/r1", "corner_axis32/r1", "corner_axis32_time/r1"]:
        s, h = data[name], histories[name]
        for key, expected in s["maxima"].items():
            observed = max(abs(float(r[key])) for r in h)
            assert np.isclose(observed, expected, rtol=1e-10, atol=1e-16), (name, key)
        e0 = float(h[0]["physical_energy_J"])
        balance = max(abs(float(r["physical_energy_J"]) - e0 - float(r["body_work_J"])
                          - float(r["traction_work_J"])) / e0 for r in h)
        assert np.isclose(balance, s["maxima"]["physical_energy"], rtol=1e-9, atol=1e-14)
        exact_rows = [r for r in mh if int(r["cells"]) == s["cells"]]
        reference_e0 = float(exact_rows[0]["reference_energy_J"])
        assert len(h) == len(exact_rows)
        assert all(float(r["time_s"]) == float(e["time_s"]) for r, e in zip(h, exact_rows))
        energy_error = max(abs(float(r["physical_energy_J"]) - float(e["reference_energy_J"]))
                           / reference_e0 for r, e in zip(h, exact_rows))
        if name != "corner_axis32_time/r1":
            assert np.isclose(energy_error, measure["details"][str(s["cells"])]["max_physical_energy_difference_to_exact_relative"], rtol=1e-12)
        # Recheck the measure-change identity at every saved time, including work.
        dk0 = float(h[0]["T_node_J"]) - float(h[0]["T_reconstructed_J"])
        du0 = float(h[0]["U_reconstructed_J"]) - float(h[0]["U_discrete_J"])
        en0 = float(h[0]["T_node_J"]) + float(h[0]["U_discrete_J"])
        for r in h:
            work = float(r["body_work_J"]) + float(r["traction_work_J"])
            rn = float(r["T_node_J"]) + float(r["U_discrete_J"]) - en0 - work
            dk = float(r["T_node_J"]) - float(r["T_reconstructed_J"])
            du = float(r["U_reconstructed_J"]) - float(r["U_discrete_J"])
            rr = float(r["physical_energy_J"]) - e0 - work
            assert abs(rr - (rn - dk + dk0 + du - du0)) < 1e-7
        config = read_json("reports/g011/" + name + "/config.snapshot.json")
        axis_rows.append(dict(cells=s["cells"], max_step_s=config["max_step_s"],
                              position_scaled=s["maxima"]["position"], velocity_scaled=s["maxima"]["velocity"],
                              physical_work_balance_relative=balance,
                              continuous_energy_error_relative=energy_error,
                              node_work_balance_relative=s["maxima"]["node_energy"],
                              initial_velocity_interpolation_scaled=s["initial_velocity_interpolation_relative"],
                              runtime_s=s["runtime_s"], peak_rss_kib=s["peak_rss_kb"],
                              accepted_steps=s["accepted_steps"], classification=s["classification"],
                              source="reports/g011/" + name))
    write_csv("g011_axis_joint_refinement.csv", axis_rows)
    fig = plt.figure(figsize=(7.1,5.2), layout="constrained")
    gs = fig.add_gridspec(2,2)
    axes = [fig.add_subplot(gs[0,0]), fig.add_subplot(gs[0,1]), fig.add_subplot(gs[1,:])]
    base = axis_rows[:3]
    for key, label in [("position_scaled", "Displacement"), ("velocity_scaled", "Velocity"),
                       ("initial_velocity_interpolation_scaled", "Initial interpolation")]:
        axes[0].loglog([r["cells"] for r in base], [100*r[key] for r in base], "o-", label=label)
    for key, label in [("physical_work_balance_relative", "Balance / numerical energy"),
                       ("continuous_energy_error_relative", "Error / exact energy")]:
        axes[1].loglog([r["cells"] for r in base], [100*r[key] for r in base], "o-", label=label)
    axes[1].axhline(1, color=".5", linestyle=":", label="1% comparison tolerance")
    for cells in (8, 16, 32):
        h = [r for r in mh if int(r["cells"]) == cells]
        axes[2].plot([float(r["time_s"])*1e6 for r in h],
                     [float(r["energy_error_relative"])*100 for r in h], label=f"{cells} intervals / axis")
    axes[0].set(xlabel="Intervals per axis", ylabel="Scaled RMS error [%]", title="Field errors")
    axes[1].set(xlabel="Intervals per axis", ylabel="Relative deviation [%]", title="Energy measures")
    axes[1].set_ylim(top=9.0)
    axes[2].set(xlabel="Time [us]", ylabel="Continuous-energy error [%]", title="Continuous-energy error")
    for ax in axes:
        ax.grid(alpha=.25, which="both")
        ax.legend(frameon=False, fontsize=8)
    axes[1].legend(loc="upper right", frameon=False, fontsize=8)
    for ax in axes[:2]:
        ax.set_xticks([8, 16, 32], ["8", "16", "32"])
        ax.tick_params(axis="x", which="minor", labelbottom=False)
    axes[2].legend(loc="upper left", ncol=3)
    save(fig, "fig_axis_joint_refinement", size=(7.1, 4.5))

    annulus_rows = []
    for name in ["staggered_annulus32_relative/r1", "staggered_annulus64_relative/r1",
                 "staggered_annulus128_relative/r1", "staggered_annulus64_time/r1", "q2_annulus32/r1"]:
        s, h = data[name], histories[name]
        drift = max(abs(float(r["physical_energy_J"])/s["initial_energy_J"]-1) for r in h)
        assert np.isclose(drift, s["max_physical_energy_relative"], rtol=1e-8, atol=3e-16)
        annulus_rows.append(dict(scheme="Q2_consistent" if name.startswith("q2") else "Q1_corner",
                                 cells=s["cells"], physical_energy_drift_relative=drift,
                                 node_energy_drift_relative=s.get("max_node_energy_relative", ""),
                                 endpoint_position_difference_to_Q1_FE64_m=s["position_rms_to_FE64_m"],
                                 endpoint_velocity_difference_to_Q1_FE64_mps=s["velocity_rms_to_FE64_mps"],
                                 runtime_s=s["runtime_s"], peak_rss_kib=s["peak_rss_kb"],
                                 accepted_steps=s["accepted_steps"], nfev=s["nfev"],
                                 classification=s["classification"], source="reports/g011/" + name,
                                 comparison_scope="inter-discretization difference; not continuum error"))
    write_csv("g011_annulus_comparison.csv", annulus_rows)
    a = data["annulus_response_audit/r1"]
    sensitivity = [dict(comparison=k, position_difference_m=v["maximum_position_difference_m"],
                        velocity_difference_mps=v["maximum_velocity_difference_mps"],
                        scope="maximum sampled RMS; Q1 spatial Cauchy difference")
                   for k, v in a["spatial_pairs"].items()]
    sensitivity.append(dict(comparison="Q1_64_maxstep_half", position_difference_m=a["time_position_difference_m"],
                            velocity_difference_mps=a["time_velocity_difference_mps"],
                            scope="saved-field time sensitivity; not a strict error bound"))
    write_csv("g011_annulus_sensitivity.csv", sensitivity)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), layout="constrained")
    for key, label in [("physical_energy_drift_relative", "Reconstructed"),
                       ("node_energy_drift_relative", "Nodal")]:
        axes[0].semilogy([r["cells"] for r in annulus_rows[:3]], [r[key]*100 for r in annulus_rows[:3]], "o-", label=label)
    axes[0].set(xlabel="Intervals per axis", ylabel="Max relative drift [%]", title="Energy measures")
    axes[1].bar(["32 to 64", "64 to 128"], [r["velocity_difference_mps"] for r in sensitivity[:2]], color="#298c82")
    axes[1].set(ylabel="Max sampled velocity difference [m/s]", title="Reference sensitivity")
    axes[0].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=.25)
    save(fig, "fig_annulus_energy_sensitivity")
    return dict(packages=len(audit), axis_rows=len(axis_rows), annulus_rows=len(annulus_rows),
                source_identity_failures=0, negative_exit_packages=sum(r["execution_exit"] == 1 for r in audit),
                histories_rechecked="MMS maxima/work balance/measure identity, continuous-energy error, free-release drift",
                scope="fixed completed second batch; no nonlinear continuum certification")


def sem_evidence():
    """Audit completed p=4 reference packages; exclude any in-progress run."""
    names = ["sem_line16", "sem_line32", "sem_line64", "sem_annulus32", "sem_annulus64", "sem_annulus128"]
    data, histories, audit = {}, {}, []
    for name in names:
        directory = "reports/g011/" + name + "/r1"
        s = read_json(directory + "/summary.json")
        config = read_json(directory + "/config.snapshot.json")
        receipt = read_json(directory + "/execution.json")
        read_bytes(directory + "/failure_boundary.md")
        h = read_history(directory)
        archived = {digest(read_bytes(str(p.relative_to(ROOT))))
                    for p in sorted((ROOT / directory).glob("source_*")) if p.is_file()}
        external = []
        for relative, sha in s["source_sha256"].items():
            if sha in archived:
                continue
            path = ROOT / relative
            assert source_matches(relative, sha), (directory, relative)
            external.append(relative)
        if s.get("state_sha256"):
            assert digest(read_bytes(directory + "/state.snapshot.npz")) == s["state_sha256"]
        assert receipt.get("exit_code") in (0, 1) and h
        if name in ("sem_line16", "sem_line32"):
            assert receipt["exit_code"] == 1 and s["classification"] == "negative_screen"
        else:
            assert receipt["exit_code"] == 0
        audit.append(dict(package=directory, classification=s["classification"],
                          execution_exit=receipt["exit_code"], source_identities=len(s["source_sha256"]),
                          external_references=len(external), state="declared SHA matched",
                          history_rows=len(h), scope="archived p=4 reference; no production rerun"))
        data[name], histories[name] = s, h
    write_csv("g011_sem_package_audit.csv", audit)

    line_rows = []
    for name in names[:3]:
        s, h = data[name], histories[name]
        assert np.isclose(max(float(r["point_u_error_rms_m"]) for r in h), s["max_point_u_rms_m"], rtol=1e-10)
        assert np.isclose(max(float(r["point_v_error_rms_mps"]) for r in h), s["max_point_v_rms_mps"], rtol=1e-10)
        assert np.isclose(max(abs(float(r["physical_energy_J"])/s["initial_energy_J"]-1) for r in h),
                          s["max_continuous_physical_energy_relative"], rtol=1e-10)
        cfg = read_json("reports/g011/" + name + "/r1/config.snapshot.json")
        line_rows.append(dict(cells=s["cells"], degree=s["degree"], endpoint_s=cfg["endpoint_s"],
                              point_u_rms_m=s["max_point_u_rms_m"], point_v_rms_mps=s["max_point_v_rms_mps"],
                              continuous_energy_error_relative=s["max_continuous_physical_energy_relative"],
                              GLL_energy_drift_relative=s["max_GLL_energy_relative"],
                              modal_direct_velocity_difference_mps=s["modal_vs_DOP853_max_v_mps"],
                              kinetic_measure_difference_J=s["kinetic_measure_difference_J"],
                              runtime_s=s["runtime_s"], peak_rss_kib=s["peak_rss_kb"],
                              classification=s["classification"], source="reports/g011/" + name + "/r1"))
    write_csv("g011_sem_line_reference.csv", line_rows)

    annulus_rows = []
    for name in names[3:]:
        s, h = data[name], histories[name]
        assert np.isclose(max(abs(float(r["physical_energy_relative"])) for r in h),
                          s["max_physical_energy_relative"], rtol=1e-8)
        assert np.isclose(max(abs(float(r["GLL_energy_relative"])) for r in h),
                          s["max_GLL_energy_relative"], rtol=1e-8)
        cfg = read_json("reports/g011/" + name + "/r1/config.snapshot.json")
        annulus_rows.append(dict(cells=s["cells"], degree=s["degree"], endpoint_s=cfg["endpoint_s"],
                                 physical_energy_drift_relative=s["max_physical_energy_relative"],
                                 GLL_energy_drift_relative=s["max_GLL_energy_relative"],
                                 physical_quadrature_difference_relative=s["max_physical_6_8_relative"],
                                 endpoint_velocity_rms_mps=s["endpoint_point_v_rms_mps"],
                                 velocity_to_Q1_FE64_mps=s["velocity_rms_to_FE64_mps"],
                                 position_to_Q1_FE64_m=s["position_rms_to_FE64_m"],
                                 runtime_s=s["runtime_s"], peak_rss_kib=s["peak_rss_kb"],
                                 accepted_steps=s["accepted_steps"], nfev=s["nfev"],
                                 classification=s["classification"], source="reports/g011/" + name + "/r1",
                                 comparison_scope="new p=4 discretization; Q1-FE64 difference is not continuum error"))
    write_csv("g011_sem_annulus_reference.csv", annulus_rows)

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.5), layout="constrained")
    x1 = [r["cells"] for r in line_rows]
    axes[0, 0].loglog(x1, [r["point_v_rms_mps"] for r in line_rows], "o-")
    axes[0, 0].axhline(.1, color=".5", linestyle=":", label="0.1 m/s tolerance")
    axes[0, 0].set(xlabel="Cells; degree 4", ylabel="Velocity RMS [m/s]", title="1D response")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[0, 1].loglog(x1, [100*r["continuous_energy_error_relative"] for r in line_rows], "s--", color="#D55E00")
    axes[0, 1].axhline(.1, color=".5", linestyle=":", label="0.1% tolerance")
    axes[0, 1].set(xlabel="Cells; degree 4", ylabel="Continuous energy error [%]", title="1D energy error")
    axes[0, 1].legend(frameon=False, fontsize=8)
    x2 = [r["cells"] for r in annulus_rows]
    axes[1, 0].loglog(x2, [100*r["physical_energy_drift_relative"] for r in annulus_rows], "o-", label="Physical energy")
    axes[1, 0].axhline(1, color=".5", linestyle=":", label="1% tolerance")
    axes[1, 0].set(xlabel="Cells; degree 4", ylabel="Energy drift [%]", title="2D energy drift")
    axes[1, 0].legend(frameon=False, fontsize=8)
    axes[1, 1].loglog(x2, [r["velocity_to_Q1_FE64_mps"] for r in annulus_rows], "s--", color="#CC79A7")
    axes[1, 1].set(xlabel="Cells; degree 4", ylabel="Velocity difference [m/s]", title="2D reference sensitivity")
    for ax in axes.flat:
        ax.grid(alpha=.25, which="both")
        ticks = x1 if ax in axes[0,:] else x2
        ax.set_xticks(ticks, [str(int(x)) for x in ticks])
        ax.set_xlim(min(ticks)/1.1, max(ticks)*1.1)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.tick_params(axis="x", which="minor", labelbottom=False)
    save(fig, "fig_sem_reference_boundary")
    return dict(packages=len(audit), line_rows=len(line_rows), annulus_rows=len(annulus_rows),
                histories_rechecked="p4 line and nonlinear annulus physical/GLL measures",
                scope="completed p=4 packages only; all six selected reference packages included")


def long_window_evidence():
    """Audit the completed full-period P1 and frozen-reference boundary checks."""
    names = ["staggered_passage192", "reference_field_audit", "staggered_passage_audit"]
    data, histories, audit = {}, {}, []
    for name in names:
        directory = "reports/g011/" + name + "/r1"
        s = read_json(directory + "/summary.json")
        read_json(directory + "/config.snapshot.json")
        receipt = read_json(directory + "/execution.json")
        read_bytes(directory + "/failure_boundary.md")
        h = read_history(directory)
        archived = {digest(read_bytes(str(p.relative_to(ROOT))))
                    for p in sorted((ROOT / directory).glob("source_*")) if p.is_file()}
        for relative, sha in s.get("source_sha256", {}).items():
            if sha in archived:
                continue
            path = ROOT / relative
            assert source_matches(relative, sha), (directory, relative)
        if s.get("state_sha256"):
            assert digest(read_bytes(directory + "/state.snapshot.npz")) == s["state_sha256"]
        assert receipt.get("exit_code") == 0 and h
        audit.append(dict(package=directory, classification=s["classification"],
                          execution_exit=receipt["exit_code"], source_identities=len(s.get("source_sha256", {})),
                          history_rows=len(h), scope="completed frozen long-window/reference audit"))
        data[name], histories[name] = s, h
    assert data["reference_field_audit"]["G008_ordering_robust_in_current_reference"] is True
    s = data["staggered_passage192"]
    long_row = dict(case="P1_192_full_period", cells=s["cells"], endpoint_s=s["endpoint_s"], steps=s["steps"],
                    max_position_error_m=s["maxima"]["point_u"], max_velocity_error_mps=s["maxima"]["point_v"],
                    physical_energy_error_relative=s["maxima"]["physical_energy"],
                    endpoint_position_error_m=s["periodic_endpoint_u_error_m"],
                    endpoint_velocity_error_mps=s["periodic_endpoint_v_error_mps"],
                    empirical_velocity_envelope_mps="", response_only_empirical_gate="",
                    classification=s["classification"], source="reports/g011/staggered_passage192/r1")
    p = data["staggered_passage_audit"]
    long_row.update(dict(spectrum_replay_max_time_u_difference_m=p["max_midpoint_time_u_difference_m"],
                         spectrum_replay_max_time_v_difference_mps=p["max_midpoint_time_v_difference_mps"],
                         endpoint_exact_semidiscrete_velocity_error_mps=p["endpoint_exact_semidiscrete_v_error_mps"]))
    rows = [long_row]
    details = data["reference_field_audit"]["details"]
    for key in ("SEM32", "SEM64", "SEM128", "Q1_32", "Q1_64", "Q1_128", "Q2_32"):
        r = details[key]
        rows.append(dict(case=key, cells="", endpoint_s=2e-6, steps="",
                         max_position_error_m=r["max_u_to_reference_m"],
                         max_velocity_error_mps=r["max_v_to_reference_mps"],
                         empirical_velocity_envelope_mps=r["empirical_velocity_envelope_mps"],
                         physical_energy_error_relative="", endpoint_position_error_m="", endpoint_velocity_error_mps="",
                         response_only_empirical_gate=r["response_only_empirical_gate"],
                         classification="reference_sensitivity", source="reports/g011/reference_field_audit/r1"))
    for key, r in data["reference_field_audit"]["G008_same_source_endpoint"].items():
        rows.append(dict(case="G008_" + key, cells="", endpoint_s=2e-6, steps="",
                         max_position_error_m=r["endpoint_u_to_SEM128_m"],
                         max_velocity_error_mps=r["endpoint_v_to_SEM128_mps"],
                         empirical_velocity_envelope_mps="", physical_energy_error_relative="",
                         endpoint_position_error_m="", endpoint_velocity_error_mps="",
                         response_only_empirical_gate="",
                         classification="endpoint_reference_only", source="reports/g011/reference_field_audit/r1"))
    write_csv("g011_reference_boundary_audit.csv", rows)
    return dict(packages=len(audit), rows=len(rows), g008_ordering="default has smaller endpoint response difference than candidate against SEM128; not a speed comparison",
                long_window="83.556 us / 66846 steps; response negative; spectrum replay time difference 0.002041 m/s",
                scope="frozen reference boundary; endpoint comparisons are not continuum truth")


def g015_field_evidence():
    """Recompute registered field norms from frozen NPZs, without time integration."""
    base = "reports/g015/"
    audit_dir = base + "field_joint_audit_current_r2"
    audit = read_json(audit_dir + "/summary.json")
    archived_rows = read_history(audit_dir)
    assert audit["classification"] == "candidate_promising"
    assert audit["production_gate"] == "HOLD" and len(audit["checks"]) == 14
    assert all(audit["checks"].values())
    for filename in ("snapshot_provenance.json", "config.snapshot.json", "reference.json",
                     "command.txt", "failure_boundary.md"):
        read_bytes(audit_dir + "/" + filename)
    states, histories, initial, summaries, sources = {}, {}, {}, {}, []

    def freeze_sources(package, source_map):
        for relative, sha in source_map.items():
            matched = source_matches(relative, sha)
            sources.append(dict(package=package, source=relative, declared_sha256=sha,
                bytes_available=matched,
                frozen_path=SOURCE_IDENTITIES.get(relative + "@" + sha, "")))

    def npz(relative, expected):
        payload = read_bytes(relative)
        assert digest(payload) == expected, relative
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            return {key: data[key].copy() for key in data.files}

    freeze_sources(audit_dir, audit["source_sha256"])
    for name, identity in audit["input_sha256"].items():
        directory = base + name
        for key, filename in (("summary", "summary.json"), ("history", "history.csv"),
                              ("initial_state", "initial_state.npz")):
            assert digest(read_bytes(directory + "/" + filename)) == identity[key]
        s = read_json(directory + "/summary.json")
        summaries[name] = s
        freeze_sources(directory, s["source_sha256"])
        for filename in ("config.snapshot.json", "reference.json", "command.txt", "failure_boundary.md"):
            read_bytes(directory + "/" + filename)
        initial[name] = npz(directory + "/initial_state.npz", s["initial_state_sha256"])
        histories[name] = np.genfromtxt(io.BytesIO(read_bytes(directory + "/history.csv")),
                                       names=True, delimiter=",")
        assert abs(histories[name]["time_s"][-1] - .005) < 1e-14
        states[name] = {}
        for filename, sha in s["snapshot_sha256"].items():
            state = npz(directory + "/snapshots/" + filename, sha)
            # Peak replays are separate from the registered field-time comparison.
            if filename.startswith("step_"):
                states[name][round(float(state["time_s"]), 12)] = state
    fine_name = "reference_fields_dt005us_r1"
    coarse_name = "reference_fields_dt01us_r1"
    ref0 = initial[fine_name]
    for name, state in initial.items():
        for key in ("reference_nodes", "displacement", "velocity", "corner_mass", "face_pairs", "material_id"):
            np.testing.assert_array_equal(state[key], ref0[key], err_msg=name + ":" + key)
    mass = ref0["corner_mass"]
    local = np.unique(ref0["face_pairs"])
    assert int(ref0["body_node_count"]) == 1185 and len(mass) == 1215
    rows = []
    for original in archived_rows:
        name, timestamp = original["kind"], round(float(original["time_s"]), 12)
        c = states[coarse_name if name == "reference_time_sensitivity" else name][timestamp]
        f = states[fine_name][timestamp]
        row = dict(kind=name, time_s=timestamp)
        for field, unit in (("displacement", "m"), ("velocity", "mps")):
            squared = np.sum((c[field] - f[field])**2, axis=1)
            for prefix, ids in (("", np.arange(len(mass))), ("local_", local)):
                key = prefix + field + "_mass_rms_" + unit
                value = float(np.sqrt(np.sum(mass[ids]*squared[ids])/np.sum(mass[ids])))
                np.testing.assert_allclose(value, float(original[key]), rtol=1e-12, atol=1e-24)
                row[key] = value
        rows.append(row)
    write_csv("g015_field_joint_snapshots.csv", rows)
    metrics = []
    ref_history = histories[fine_name]
    ref_impulse = float(ref_history["lead_contact_impulse_Ns"][-1])
    ref_speed = float(ref_history["relative_com_velocity_z_mps"][-1])
    common_times = set(states[coarse_name]) & set(states[fine_name])
    for name in audit["candidate_metrics"]:
        common_times &= set(states[name])
    for name, recorded in audit["candidate_metrics"].items():
        h = histories[name]
        field_rows = [r for r in rows if r["kind"] == name]
        first = np.flatnonzero(h["min_gap_m"] < 0)[0]
        release = np.flatnonzero((h["min_gap_m"] >= 0) & (np.arange(len(h)) > first))[0]
        assert np.all(h["min_gap_m"][release:] >= 0)
        measured = dict(branch=name, compared_snapshots=len(field_rows),
            first_contact_s=float(h["time_s"][first]), release_s=float(h["time_s"][release]))
        for short, full in (("displacement_mass_rms_m", "field_displacement_mass_rms_m"),
                            ("velocity_mass_rms_mps", "field_velocity_mass_rms_mps"),
                            ("local_displacement_mass_rms_m", "local_displacement_mass_rms_m"),
                            ("local_velocity_mass_rms_mps", "local_velocity_mass_rms_mps")):
            measured["max_" + full] = max(r[short] for r in field_rows)
        measured.update(
            final_lead_contact_impulse_Ns=float(h["lead_contact_impulse_Ns"][-1]),
            final_relative_com_velocity_z_mps=float(h["relative_com_velocity_z_mps"][-1]),
            max_abs_H_h_delta_J=float(abs(h["mechanical_delta_J"]).max()),
            max_abs_axial_momentum_delta_Ns=float(abs(h["axial_momentum_delta_Ns"]).max()),
            max_abs_action_reaction_impulse_residual_Ns=float(abs(h["action_reaction_impulse_residual_Ns"]).max()),
            max_feedback_ratio=float(np.max(h["next_P2G_feedback"][1:]/h["next_P2G_bound"][1:])))
        for key, value in recorded.items():
            if key != "event":
                np.testing.assert_allclose(measured[key], value, rtol=1e-12, atol=1e-24)
        for key in ("first_contact_s", "release_s"):
            np.testing.assert_allclose(measured[key], recorded["event"][key], rtol=0, atol=1e-14)
        measured.update(final_impulse_difference_Ns=abs(measured["final_lead_contact_impulse_Ns"]-ref_impulse),
            final_separation_speed_difference_mps=abs(measured["final_relative_com_velocity_z_mps"]-ref_speed),
            common_time_velocity_peak_mps=max(r["velocity_mass_rms_mps"] for r in field_rows if r["time_s"] in common_times),
            recorded_runtime_s=summaries[name]["runtime_s"], recorded_peak_rss_KiB=summaries[name]["peak_rss_kib"],
            source=base + name)
        metrics.append(measured)
    write_csv("g015_field_joint_metrics.csv", metrics)
    write_csv("g015_field_joint_sources.csv", sources)
    event_rows = []
    for name in (coarse_name, fine_name):
        h, s = histories[name], summaries[name]
        first = np.flatnonzero(h["min_gap_m"] < 0)[0]
        release = np.flatnonzero((h["min_gap_m"] >= 0) & (np.arange(len(h)) > first))[0]
        event_rows.append(dict(branch=name, history_rows=len(h),
            recorded_first_contact_s=s["first_contact_time_s"], recorded_release_s=s["first_release_time_s"],
            sampled_first_contact_s=float(h["time_s"][first]), sampled_release_s=float(h["time_s"][release])))
    write_csv("g015_reference_event_sampling.csv", event_rows)
    fig, axes = plt.subplots(1, 2, layout="constrained")
    for name, color, marker, label in (
        ("candidate_fields_dt01us_r1", "#D55E00", "o", "Retained material: 0.1 μs"),
        ("candidate_fields_dt005us_r1", "#0072B2", "s", "Retained material: 0.05 μs"),
        ("reference_time_sensitivity", "#666666", "^", "Reference step sensitivity")):
        selected = [r for r in rows if r["kind"] == name]
        for ax, key in zip(axes, ("velocity_mass_rms_mps", "local_velocity_mass_rms_mps")):
            ax.plot([r["time_s"]*1e3 for r in selected], [r[key]*1e7 for r in selected],
                    marker + "-", color=color, label=label)
    for ax, title in zip(axes, ("Whole material field", "Interface-corner subset")):
        ax.set(xlabel="Time [ms]", ylabel=r"Velocity RMS difference [$10^{-7}$ m/s]",
               title=title, xlim=(-.04, 5.08), ylim=(0, None))
        ax.axvline(4.8773, color="#666666", ls=":", lw=.7)
    axes[0].legend(loc="upper left", fontsize=7.5)
    axes[1].text(.04, .96, "Release ≈ 4.8773 ms", ha="left", va="top", transform=axes[1].transAxes, fontsize=8)
    save(fig, "fig_g015_field_joint_audit", panel_axes=list(axes), size=(7.1, 3.1))
    # Plot the archived corner values directly; no spatial interpolation or new dynamics.
    map_times = (.0025, .0048773)
    map_branches = (("candidate_fields_dt01us_r1", .1),
                    ("candidate_fields_dt005us_r1", .05))
    assert set(map_times) <= common_times
    fig, axes = plt.subplots(2, 2, layout="constrained", sharex=True, sharey=True)
    norm = LogNorm(vmin=1e-11, vmax=2e-6, clip=True)
    spatial_rows, spatial_metrics = [], []
    for row_index, (name, dt_us) in enumerate(map_branches):
        for column_index, timestamp in enumerate(map_times):
            ax = axes[row_index, column_index]
            reference = states[fine_name][timestamp]
            candidate = states[name][timestamp]
            coordinates = ref0["reference_nodes"] + reference["displacement"]
            delta_v = candidate["velocity"] - reference["velocity"]
            difference = np.linalg.norm(delta_v, axis=1)
            assert coordinates.shape == delta_v.shape == (1215, 2)
            assert np.isfinite(difference).all()
            assert ref0["face_pairs"].shape == (2, 14, 2)
            for side in ref0["face_pairs"]:
                for segment in side:
                    points = coordinates[segment]
                    ax.plot(points[:, 0], points[:, 1], color="#46525F", lw=.55, zorder=1)
            dots = ax.scatter(coordinates[:, 0], coordinates[:, 1], c=difference,
                              s=7, cmap="magma", norm=norm, linewidths=0, zorder=2)
            ax.set(title=f"t = {timestamp*1e3:g} ms; Δt = {dt_us:g} μs",
                   xlim=(1.45, 6.15), ylim=(-.025, .355),
                   xticks=[2, 3, 4, 5, 6], yticks=[0, .1, .2, .3])
            if row_index == 1:
                ax.set_xlabel("Axial coordinate z [m]")
            if column_index == 0:
                ax.set_ylabel("Radial coordinate r [m]")
            spatial_metrics.append(dict(branch=name, time_s=timestamp,
                min_velocity_difference_mps=float(difference.min()),
                max_velocity_difference_mps=float(difference.max()),
                mass_rms_velocity_difference_mps=float(np.sqrt(np.sum(mass*difference**2)/np.sum(mass)))))
            for corner in range(len(mass)):
                spatial_rows.append(dict(branch=name, dt_us=dt_us, time_s=timestamp,
                    corner=corner, body=1 if corner < int(ref0["body_node_count"]) else 2,
                    reference_z_m=float(coordinates[corner, 0]),
                    reference_r_m=float(coordinates[corner, 1]),
                    velocity_difference_z_mps=float(delta_v[corner, 0]),
                    velocity_difference_r_mps=float(delta_v[corner, 1]),
                    velocity_difference_norm_mps=float(difference[corner])))
    colorbar = fig.colorbar(dots, ax=list(axes.flat), fraction=.035, pad=.025,
                           ticks=[1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6])
    colorbar.set_label(r"Velocity difference $|v_h-v_{\rm ref}|$ [m/s]")
    write_csv("g015_spatial_velocity_difference.csv", spatial_rows)
    save(fig, "fig_g015_spatial_velocity_difference", panel_axes=list(axes.flat),
         size=(7.1, 4.5), grid=False)
    return dict(classification=audit["classification"], registered_checks=audit["checks"],
        field_rows=len(rows), candidate_metrics=metrics, common_saved_times=sorted(common_times),
        reference_event_sampling=event_rows,
        spatial_error_map=dict(reference=fine_name, corners=1215, rows=len(spatial_rows),
            saved_times_s=list(map_times), panels=spatial_metrics,
            coordinates="fine-reference deformed material corners; axial z then radial r",
            color_scale="shared logarithmic scale, 1e-11 to 2e-6 m/s; CSV values unchanged",
            interpolation="none", geometry_aspect="not equal scale"),
        source_entries=len(sources), unavailable_sources=[r for r in sources if not r["bytes_available"]],
        numerical_integration=False, production_gate="HOLD",
        limits=["6/7 saved-frame field maxima; no maximum over all internal steps",
                "Reference summary events are step-level; fine-reference history is saved every two steps",
                "Two time levels in a fixed matching geometry; no spatial continuum error bound",
                "Declared historical source hashes are distinct from available execution bytes"])


def g016_spatial_controls():
    """Admit directional refinement, factor and restart archives; no solver imports."""
    base = "reports/g016/"
    sources, packages, initial, histories, configs = [], {}, {}, {}, {}
    verified_inputs, verified_snapshots = set(), set()

    def verify(path, sha):
        payload = read_bytes(path)
        assert digest(payload) == sha, ("G016 archived identity", path)
        verified_inputs.add(path)
        return payload

    def npz(path, sha=None):
        payload = verify(path, sha) if sha else read_bytes(path)
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            return {key: data[key].copy() for key in data.files}

    def ingest(directory):
        if directory in packages:
            return packages[directory]
        s = read_json(directory + "/summary.json")
        packages[directory] = s
        for path, sha in s.get("source_sha256", {}).items():
            matched = source_matches(path, sha)
            sources.append(dict(package=directory, source=path, declared_sha256=sha,
                bytes_available=matched,
                frozen_path=SOURCE_IDENTITIES.get(path + "@" + sha, "")))
        for path, identity in s.get("input_sha256", {}).items():
            if isinstance(identity, dict):
                for key, filename in (("summary", "summary.json"), ("history", "history.csv"),
                                      ("initial_state", "initial_state.npz")):
                    if key in identity:
                        verify(path + "/" + filename, identity[key])
            else:
                verify(path, identity)
        for path, sha in s.get("comparison_contract_sha256", {}).items():
            verify(path, sha)
        for filename in ("config.snapshot.json", "reference.json", "command.txt", "failure_boundary.md"):
            if (ROOT / directory / filename).is_file():
                read_bytes(directory + "/" + filename)
        if (ROOT / directory / "config.snapshot.json").is_file():
            configs[directory] = read_json(directory + "/config.snapshot.json")
        return s

    def run(directory):
        s = ingest(directory)
        if directory not in initial:
            initial[directory] = npz(directory + "/initial_state.npz", s["initial_state_sha256"])
            histories[directory] = np.genfromtxt(io.BytesIO(read_bytes(directory + "/history.csv")),
                                                 names=True, delimiter=",")
        return s, initial[directory], histories[directory]

    def snapshot(directory, t, identities):
        dt = configs[directory]["dt_s"]
        path = directory + f"/snapshots/step_{round(t/dt):06d}.npz"
        sha = identities.get(path)
        if sha is None:
            sha = packages[directory]["snapshot_sha256"][Path(path).name]
        state = npz(path, sha)
        np.testing.assert_allclose(float(state["time_s"]), t, rtol=0, atol=1e-14)
        verified_snapshots.add(path)
        return state

    def norms(a, b, mass, local):
        result = {}
        for field, unit in (("displacement", "m"), ("velocity", "mps")):
            delta = a[field] - b[field]
            for prefix, ids in (("", np.arange(len(mass))), ("local_", local)):
                result[prefix + field + "_mass_rms_" + unit] = float(np.sqrt(
                    np.sum(mass[ids, None] * delta[ids]**2) / np.sum(mass[ids])))
        return result

    final = ingest(base + "final_joint_audit_r1")
    assert final["classification"] == "diagnostic_only" and final["production_gate"] == "HOLD"
    assert not final["checks"]["continuum_space_convergence_verified"]
    pair_names = ["pair_level2_full_audit_r2", "pair_level4_dt005_full_audit_r2",
                  "pair_level2_volume4_full_audit_r4", "pair_level2_surface4_full_audit_r2",
                  "pair_level2_background_full_audit_r1"]
    pair_rows, field_rows = [], []
    for name in pair_names:
        d = base + name
        a = ingest(d)
        assert a["classification"] == "candidate_promising" and len(a["checks"]) == 23
        assert all(a["checks"].values())
        c, r = a["candidate"], a["reference"]
        cs, ci, ch = run(c)
        rs, ri, rh = run(r)
        for key in ("reference_nodes", "displacement", "velocity", "face_pairs"):
            np.testing.assert_array_equal(ci[key], ri[key])
        np.testing.assert_allclose(np.max(abs(ci["corner_mass"]-ri["corner_mass"])),
                                   a["max_corner_mass_difference_kg"], rtol=1e-12, atol=1e-24)
        local = np.unique(ci["face_pairs"])
        measured = []
        for archived in read_history(d):
            t = float(archived["time_s"])
            row = norms(snapshot(c, t, a["snapshot_sha256"]),
                        snapshot(r, t, a["snapshot_sha256"]), ci["corner_mass"], local)
            for key, value in row.items():
                np.testing.assert_allclose(value, float(archived[key]), rtol=1e-12, atol=1e-24)
            measured.append(row)
            field_rows.append(dict(comparison=name, time_s=t, **row))
        assert len(measured) == 5
        first = np.flatnonzero(ch["min_gap_m"] < 0)[0]
        release = np.flatnonzero((ch["min_gap_m"] >= 0) & (np.arange(len(ch)) > first))[0]
        assert np.all(ch["min_gap_m"][release:] >= 0)
        assert abs(ch["time_s"][-1] - .005) < 1e-14
        measured_metrics = dict(
            impulse_error_Ns=float(abs(ch["lead_contact_impulse_Ns"][-1]-rh["lead_contact_impulse_Ns"][-1])),
            separation_speed_error_mps=float(abs(ch["relative_com_velocity_z_mps"][-1]-rh["relative_com_velocity_z_mps"][-1])),
            max_relative_H_h_change=float(np.max(abs(ch["mechanical_delta_J"]))/ch["H_h_J"][0]),
            max_feedback_ratio=float(np.max(ch["next_P2G_feedback"][1:]/ch["next_P2G_bound"][1:])))
        for key in measured[0]:
            name_in_audit = "max_sampled_" + ("field_" if not key.startswith("local_") else "") + key
            measured_metrics[name_in_audit] = max(row[key] for row in measured)
        for key, value in measured_metrics.items():
            np.testing.assert_allclose(value, a[key], rtol=1e-12, atol=1e-24)
        for key, value in (("first_contact_s", ch["time_s"][first]),
                           ("first_release_s", ch["time_s"][release])):
            np.testing.assert_allclose(value, a["events"][key], rtol=0, atol=1e-14)
        pair_rows.append(dict(comparison=name, level=configs[c]["level"], factor=configs[c]["factor"],
            step_us=configs[c]["dt_s"]*1e6, saved_frames=len(measured), **measured_metrics,
            first_contact_s=float(ch["time_s"][first]), release_s=float(ch["time_s"][release]),
            reference_first_contact_s=rs["first_contact_s"], reference_release_s=rs["first_release_s"],
            candidate_history_rows=len(ch), reference_history_rows=len(rh),
            runtime_s=cs["runtime_s"], peak_rss_KiB=cs["peak_rss_kib"],
            candidate_classification=cs["classification"], pair_classification=a["classification"],
            source=d))
    write_csv("g016_same_space_metrics.csv", pair_rows)
    write_csv("g016_saved_field_checks.csv", field_rows)

    factor_rows = []
    for factor in ("surface4", "background"):
        d = base + "factor_" + factor + "_full_audit_r1"
        a = ingest(d)
        assert a["classification"] == "diagnostic_only" and all(a["checks"].values())
        c = base + "candidate_level2_5ms_r1"
        v = base + "candidate_level2_" + factor + "_5ms_r1"
        cs, ci, ch = run(c)
        vs, vi, vh = run(v)
        for key, expected in a["max_abs_history_difference"].items():
            np.testing.assert_allclose(float(np.max(abs(ch[key]-vh[key]))), expected, rtol=1e-12, atol=1e-24)
        for archived in read_history(d):
            t = float(archived["time_s"])
            measured = norms(snapshot(c, t, {}), snapshot(v, t, {}), ci["corner_mass"], np.unique(ci["face_pairs"]))
            for key, value in measured.items():
                np.testing.assert_allclose(value, float(archived[key]), rtol=1e-12, atol=1e-24)
        factor_rows.append(dict(factor=factor, saved_frames=len(a["common_snapshot_times_s"]),
            peak_displacement_difference_m=a["max_sampled_field_displacement_mass_rms_m"],
            peak_velocity_difference_mps=a["max_sampled_field_velocity_mass_rms_mps"],
            peak_history_impulse_difference_Ns=a["max_abs_history_difference"]["lead_contact_impulse_Ns"],
            maximum_variant_feedback_ratio=a["max_feedback_ratio"], source=d))
    write_csv("g016_factor_controls.csv", factor_rows)

    spatial_dir = base + "reference_space_fine_time_audit_r1"
    spatial = ingest(spatial_dir)
    spatial_history = read_history(spatial_dir)
    spatial_rows = []
    for pair, metrics in spatial["metrics"].items():
        rr = [r for r in spatial_history if r["pair"] == pair]
        for field, unit in (("displacement", "m"), ("velocity", "mps")):
            key = field + "_mass_rms_" + unit
            value = max(float(row[key]) for row in rr)
            np.testing.assert_allclose(value, metrics["max_sampled_" + key], rtol=1e-12)
        spatial_rows.append(dict(adjacent_levels=pair, compared_times=len(rr), **metrics,
            interpretation="xi-only subdivision; maxima of archived common-point norms", source=spatial_dir))
    assert spatial["adjacent_difference_trend"] == dict(displacement=True, velocity=False)
    write_csv("g016_directional_space.csv", spatial_rows)
    write_csv("g016_directional_space_frames.csv", spatial_history)
    ref_time = ingest(base + "reference_level4_time_audit_r1")
    spectrum = ingest(base + "linear_spectrum_current_r1")
    spectrum_rows = read_history(base + "linear_spectrum_current_r1")
    write_csv("g016_stability_boundary.csv", spectrum_rows)
    failed_steps = []
    for name in ("candidate_level4_sparse_pilot_r1", "candidate_level4_dense_stability_r1"):
        directory = base + name
        failure = ingest(directory)
        assert failure["classification"] == "negative_screen"
        assert failure["steps_accepted"] == 520 and "Inverted axisymmetric material element" in failure["exception"]
        verify(directory + "/initial_state.npz", failure["initial_state_sha256"])
        read_bytes(directory + "/history.csv")
        failed_steps.append(dict(source=directory, step=failure["steps_accepted"],
                                 classification=failure["classification"]))

    restart_rows = []
    for name in ("resume_level2_pilot_audit_r1", "resume_level2_peak_full_audit_r1",
                 "resume_level2_unload_full_audit_r1", "resume_level4_sparse_full_audit_r1"):
        d = base + name
        a = ingest(d)
        assert a["classification"] == "local_contract_passed" and all(a["checks"].values())
        continuous, restarted = a["continuous"], a["restarted"]
        ingest(continuous)
        rs = ingest(restarted)
        h0, h1 = read_bytes(continuous+"/history.csv"), read_bytes(restarted+"/history.csv")
        assert h0 == h1
        paths = [p for p in a["input_sha256"] if p.endswith(".full.npz")]
        assert len(paths) == 2
        x, y = (npz(p, a["input_sha256"][p]) for p in paths)
        assert set(x) == set(y) and len(x) == 115
        for key in x:
            np.testing.assert_array_equal(x[key], y[key], err_msg=name + ":" + key)
        checkpoint_path = Path(rs["resume_checkpoint"])
        # Historic absolute roots are provenance, not a portable execution path.
        checkpoint = continuous + "/" + checkpoint_path.name
        assert checkpoint_path.as_posix().endswith(checkpoint)
        verify(checkpoint, rs["resume_checkpoint_sha256"])
        cfg = configs[restarted]
        step = int(Path(checkpoint).name.split("_")[1].split(".")[0])
        restart_rows.append(dict(comparison=name, start_s=step*cfg["dt_s"],
            endpoint_s=cfg["endpoint_s"], identical_fields=len(x),
            identical_history_rows=len(h0.decode().splitlines())-1,
            history_bytes_identical=True, checkpoint_arrays_identical=True,
            same_machine_only=True, runtime_s=rs["runtime_s"], peak_rss_KiB=rs["peak_rss_kib"], source=d))
    write_csv("g016_restart_identity.csv", restart_rows)
    write_csv("g016_evidence_sources.csv", sources)

    # Use archived initial reference meshes, showing the unchanged interface direction.
    from matplotlib.collections import LineCollection
    fig = plt.figure(layout="constrained")
    # Panel (c) sits hard against the page edge and its title is clipped by the
    # exact-page save; reserve right-hand room.
    fig.get_layout_engine().set(rect=(0, 0, .93, 1))
    grid = fig.add_gridspec(2, 6, height_ratios=[.45, 1])
    mesh_axes = [fig.add_subplot(grid[0, 2*i:2*i+2]) for i in range(3)]
    bottom = [fig.add_subplot(grid[1, :3]), fig.add_subplot(grid[1, 3:])]
    references = ["reports/g015/reference_fields_dt01us_r1", base+"reference_level2_5ms_r1",
                  base+"reference_level4_dt005_5ms_r1"]
    for ax, level, directory in zip(mesh_axes, (1, 2, 4), references):
        _, state, _ = run(directory)
        nodes = state["reference_nodes"]
        split = int(state["body_node_count"])
        ids = state["quadrature_ids"]
        ids = ids[np.all(ids >= split, axis=1)]
        outlines = nodes[ids[:, [0, 1, 2, 3, 0]]]
        ax.add_collection(LineCollection(outlines, colors="#0072B2", linewidths=.6))
        faces = np.asarray(state["face_pairs"])
        target_faces = faces.reshape(-1, 2)
        target_faces = target_faces[np.all(target_faces >= split, axis=1)]
        ax.add_collection(LineCollection(nodes[target_faces], colors="#D55E00", linewidths=1.6))
        ax.autoscale()
        ax.set_aspect("equal")
        ax.set(xlabel="Axial coordinate [m]", ylabel="Radius [m]" if level == 1 else "",
               title=f"Target mesh: level {level}")
    for ax, key, scale, label, color in (
        (bottom[0], "max_sampled_displacement_mass_rms_m", 1e6, "Displacement RMS difference [μm]", "#0072B2"),
        (bottom[1], "max_sampled_velocity_mass_rms_mps", 1e3, "Velocity RMS difference [mm/s]", "#D55E00")):
        values = [r[key]*scale for r in spatial_rows]
        ax.bar([0, 1], values, color=color, width=.48, alpha=.85)
        for x, value in enumerate(values):
            ax.text(x, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set(xticks=[0, 1], xticklabels=["1 → 2", "2 → 4"], ylim=(0, max(values)*1.24),
               xlabel="Adjacent directional levels", ylabel=label,
               title="Displacement sensitivity" if scale == 1e6 else "Velocity sensitivity")
    save(fig, "fig_g016_directional_controls", panel_axes=mesh_axes+bottom, size=(7.1, 4.0), grid=False)
    return dict(classification=final["classification"], production_gate="HOLD",
        same_space_pairs=pair_rows, recomputed_pair_field_frames=len(field_rows),
        recomputed_factor_frames=sum(r["saved_frames"] for r in factor_rows),
        directional_space=spatial_rows, restart=restart_rows,
        reference_time_sensitivity=ref_time["reference_uncertainty_sampled"],
        archived_linear_spectrum_checks=spectrum["checks"],
        retained_failed_step_controls=failed_steps,
        verified_input_files=len(verified_inputs), verified_selected_snapshots=len(verified_snapshots),
        source_entries=len(sources), unavailable_sources=[r for r in sources if not r["bytes_available"]],
        numerical_integration=False,
        limits=["Directional cross-space norms admitted from archived common-point audit; not recomputed from fields here",
                "Five common field frames per same-space pair; eight per factor comparison",
                "Volume4 is compared to the baseline 2x2 reference; it is a registered quadrature contrast",
                "xi-only refinement; fixed eta edges and 14 paired interface segments",
                "Level4 step is halved for stability; cross-level candidate differences are not a time-convergence series",
                "Restart equality checks recorded arrays and histories on one machine",
                "Linear spectrum is an archived local stability indicator, not a nonlinear global bound"])


def elastic_evidence():
    """Offline all-node reconstruction of every saved elastic step; no runner import."""
    (PAPER / 'figures').mkdir(parents=True, exist_ok=True)
    (PAPER / 'latex/figures').mkdir(parents=True, exist_ok=True)
    root = PAPER / 'experiments/elastic_transfer/r1'
    for name, expected in json.loads((root/'manifest.json').read_text()).items():
        assert digest((root/name).read_bytes()) == expected, name
    records=[]; histories={}; fields={}; checks=[]
    for path in sorted(root.glob('n*_steps*')):
        cfg=json.loads((path/'config.json').read_text())
        n,dt=cfg['n'],cfg['dt']; D=.25/n**2
        data=np.load(path/'state.snapshot.npz'); X=data['X'];m=data['m'];V=data['V0'];t=data['times'];states=data['states']
        old=json.loads((path/'summary.json').read_text())
        h={k:np.array([float(r[k]) for r in csv.DictReader((path/'history.csv').open())]) for k in ['time','physical','physical_relative_change','velocity_rms','position_rms','cumulative_scatter_loss','cumulative_fit_loss','cumulative_delta_auxiliary','cumulative_force_storage_residual']}
        # Assemble dense, periodic all-node matrices, independently of runner stencils.
        worst=np.zeros(4); term_error=0.; identity=0.; sums=np.zeros(4)
        for k in range(len(t)-1):
            x,v,C,F=states[k]; xn,vn,Cn,Fn=states[k+1]
            d=(np.arange(n)[None,:]/n-x[:,None]+.5)%1-.5
            q=np.abs(d*n)
            w=np.where(q<.5,.75-q*q,np.where(q<1.5,.5*(1.5-q)**2,0.))
            dw=np.where(q<.5,2*d*n*n,np.where(q<1.5,np.sign(d)*n*(1.5-q),0.))
            a=m[:,None]*w;mi=a.sum(axis=0)
            local=v[:,None]+C[:,None]*d
            y=np.sum(a*local,axis=0)/mi
            f=-np.sum((V*(F-1)*F)[:,None]*dw,axis=0)
            yp=y+dt*f/mi
            vv=w@yp;cc=np.sum(w*d*yp,axis=1)/D
            reconstructed=np.array([x+dt*vv,vv,cc,F*(1+dt*(dw@yp))])
            worst=np.maximum(worst,np.max(abs(reconstructed-states[k+1]),axis=1))
            Ls=.5*np.sum(a*(local-y)**2)
            Lf=.5*np.sum(a*(yp-vv[:,None]-cc[:,None]*d)**2)
            dA=.5*D*np.dot(m,cc**2-C**2)
            W=dt*np.dot(.5*(y+yp),f)
            dU=.5*np.dot(V,(Fn-1)**2-(F-1)**2)
            terms=np.array([Ls,Lf,dA,W+dU]);sums+=terms
            archived=np.array([h[z][k+1] for z in ['cumulative_scatter_loss','cumulative_fit_loss','cumulative_delta_auxiliary','cumulative_force_storage_residual']])
            term_error=max(term_error,float(max(abs(sums-archived))))
            dE=.5*np.dot(m,vn**2-v**2)+dU
            identity=max(identity,abs(dE-(-Ls-Lf-dA+W+dU)))
        E=.5*np.sum(states[:,1]**2*m,axis=1)+.5*np.sum((states[:,3]-1)**2*V,axis=1)
        vr=2*np.pi*.01*np.cos(2*np.pi*t[:,None])*np.sin(2*np.pi*X)
        xr=X+.01*np.sin(2*np.pi*t[:,None])*np.sin(2*np.pi*X)
        ve=np.sqrt(np.sum(m*(states[:,1]-vr)**2,axis=1))
        ue=np.sqrt(np.sum(m*(states[:,0]-xr)**2,axis=1))
        assert max(worst)<2e-12 and term_error<2e-15 and identity<2e-15
        assert np.max(abs(E-h['physical']))<2e-17
        assert np.max(abs(ve-h['velocity_rms']))<2e-15
        assert np.max(abs(ue-h['position_rms']))<2e-15
        assert abs(np.sqrt(np.trapezoid(ve**2,t))-old['velocity_L2_time'])<2e-15
        checks.append(dict(case=path.name,steps=len(t)-1,state_max_abs_error=worst.tolist(),cumulative_term_max_abs_error=term_error,stage_identity_max_abs_error=identity))
        records.append({k:v for k,v in old.items() if k!='cumulative'})
        histories[(n,cfg['steps'])]=h;fields[(n,cfg['steps'])]=(X,t,states,vr)
    write_csv('data_elastic_mpm_refinement.csv',records)
    (PAPER/'data_elastic_mpm_offline_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    # Space-time field, energy partition and temporal comparison share one figure.
    fig,axs=plt.subplots(2,2,layout='constrained')
    # The (a) colour-bar label and the (b) y-axis label otherwise nearly touch.
    fig.get_layout_engine().set(w_pad=.11)
    X,t,states,vr=fields[(64,512)];h=histories[(64,512)]; E0=h['physical'][0]
    im=axs[0,0].pcolormesh(X,t,states[:,1],shading='nearest',cmap='RdBu_r',vmin=-.063,vmax=.063,rasterized=True)
    fig.colorbar(im,ax=axs[0,0],label='Particle velocity')
    axs[0,0].set(title='Elastic wave, 64 cells',xlabel='Material coordinate X',ylabel='Time / period')
    axs[0,0].grid(False)
    ax=axs[0,1]
    ax.plot(t,h['physical_relative_change']*100,'k',label='Physical energy change')
    ax.plot(t,-100*(h['cumulative_scatter_loss']+h['cumulative_fit_loss'])/E0,label=r'$-\sum(L_s+L_f)$')
    ax.plot(t,100*h['cumulative_force_storage_residual']/E0,label=r'$\sum R_{WU}$')
    ax.plot(t,-100*h['cumulative_delta_auxiliary']/E0,label=r'$-\Delta K_a$')
    # Extra headroom keeps the two-column legend clear of the curves; the legend is
    # inset from the left spine so its handles no longer sit on the y-axis ticks.
    ax.set(title='Accumulated terms',xlabel='Time / period',ylabel='Contribution / initial energy [%]',ylim=(-0.70,1.95))
    ax.legend(fontsize=7.5,loc='upper left',bbox_to_anchor=(0.03,1.0),ncol=1,labelspacing=.25,handlelength=2.0,frameon=False)
    temporal=[next(r for r in records if r['n']==64 and r['steps']==s) for s in (256,512,1024)]
    xx=np.arange(3)
    for key,label in [('max_physical_relative_change','Maximum deviation'),('final_physical_relative_change','Final loss')]:
        axs[1,0].plot(xx,[100*abs(r[key]) for r in temporal],'o-',label=label)
    axs[1,0].set(title='Energy under time refinement',xticks=xx,xticklabels=['1/256','1/512','1/1024'],xlabel='Time step (64 cells)',ylabel='Initial energy [%]');axs[1,0].legend()
    axs[1,1].plot(xx,[r['velocity_L2_time']*1e4 for r in temporal],'o-',label='Full-period velocity error')
    axs[1,1].set(title='Response under\ntime refinement',xticks=xx,xticklabels=['1/256','1/512','1/1024'],xlabel='Time step (64 cells)',ylabel=r'Time $L^2$ of RMS error [$10^{-4}$]')
    save(fig,'fig_elastic_mpm_energy_response',panel_axes=axs.ravel(),size=(7.1,5.3))
    # Archival axisymmetric implementation: validate identities in the histories.
    base=PAPER/'experiments/ordinary_elastic_archive/r1'
    manifest=json.loads((base/'manifest.json').read_text())
    for original,entry in manifest['files'].items():
        assert digest((base/entry['archive']).read_bytes())==entry['sha256'],original
    rows=[];circle_hist=[];reference_checks=[]
    reference_field=base/'ordinary_reference_fields_20261018_r8/q4_n32_fields.npz'
    reference_sha=digest(reference_field.read_bytes())
    names=['ordinary_time_refinement_20261019_dt500','ordinary_time_refinement_20261019_dt250','ordinary_time_refinement_20261019_dt125','ordinary_spatial_refinement_20261019_dx00625_r1','ordinary_cross_refinement_20261019_dx00625_dt125_r1']
    for name in names:
        path=base/name;s=json.loads((path/'summary.json').read_text())
        ref=json.loads((path/'reference_identity.json').read_text())
        assert ref['field_sha256']==reference_sha, (name, 'reference field mismatch')
        reference_checks.append(dict(package=name, original_summary=ref['summary'],
                                     original_summary_sha256=ref['summary_sha256'],
                                     frozen_field=str(reference_field.relative_to(base)),
                                     field_sha256=reference_sha, same_field_bytes=True))
        raw=list(csv.DictReader((path/'history.csv').open()));h={k:np.array([float(r[k]) for r in raw]) for k in raw[0]}
        assert abs(h['time_s'][-1]-.00225)<1e-15 and s['failure'] is None
        assert np.max(abs(h['E_phys_J']-h['K_trans_J']-h['U_elastic_J']))<1e-17
        assert np.max(abs(h['E_rel']-(h['E_phys_J']/h['E_phys_J'][0]-1)))<1e-14
        dt=float(s['parameters']['dt_s']); dx=float(s['parameters']['dx_m'])
        row=dict(package=name,dx_m=dx,dt_s=dt,steps=int(h['step'][-1]),energy_change=h['E_rel'][-1],u_error_m=h['u_error_m'][-1],v_error_m_s=h['v_error_m_s'][-1])
        rows.append(row);circle_hist.append(h)
    write_csv('data_ordinary_elastic_refinement.csv',rows)
    fig,axs=plt.subplots(1,2,layout='constrained')
    for h,r in zip(circle_hist[:3],rows[:3]):
        label=f"{r['dt_s']*1e6:g} μs"
        axs[0].plot(h['time_s']*1e3,h['E_rel']*100,label=label)
        axs[1].plot(h['time_s']*1e3,h['v_error_m_s']*1e3,label=label)
    axs[0].set(title='Particle physical energy',xlabel='Time [ms]',ylabel='Relative change [%]')
    axs[1].set(title='Velocity difference from Q4',xlabel='Time [ms]',ylabel='Volume RMS [mm/s]')
    for ax in axs:ax.legend(title='Time step')
    save(fig,'fig_ordinary_elastic_cylinder',size=(7.1,2.65))
    for stem in ['fig_elastic_mpm_energy_response','fig_ordinary_elastic_cylinder']:
        shutil.copy2(PAPER/'figures'/f'{stem}.pdf',PAPER/'latex/figures'/f'{stem}.pdf')
    out=PAPER/'reproduction/editorial_r16';out.mkdir(exist_ok=True,parents=True)
    (out/'offline_audit.json').write_text(json.dumps(dict(elastic_steps=sum(c['steps'] for c in checks),elastic_checks=checks,cylinder_cases=rows,cylinder_reference_checks=reference_checks,figures=FIGURE_LAYOUTS),indent=2)+'\n')
    print(json.dumps(dict(elastic_steps=sum(c['steps'] for c in checks),cylinder_cases=len(rows),status='passed')))


def main():
    (PAPER / "figures").mkdir(exist_ok=True)
    packages = {
        "line_wave": "g008_constrained_line_wave_20261007_r1",
        "two_body": "g008_constrained_two_body_followup_20261007_r2",
        "axisymmetric_B2": "g008_constrained_axisymmetric_B2_20261007_r1",
    }
    host = {name: summary(path) for name, path in packages.items()}
    rows, costs = [], []
    for case, data in host.items():
        costs.append(dict(case=case, package_runtime_s=data["runtime_s"],
                          package_peak_rss_kb=data["peak_rss_kb"],
                          scope="whole package; not cost per resolution",
                          source="reports/" + packages[case]))
        for branch in data["branches"]:
            mode = ("fixed_h_time" if branch["label"] == "fixed_dx_time" else
                    "fixed_dt_space" if case == "two_body" else "coupled_h_dt")
            rows.append(dict(
                case=case, label=branch["label"], refinement_kind=mode,
                cells=branch["cells"], particles=branch["particle_count"],
                dt_s=branch["dt_s"], endpoint_s=branch["endpoint_s"],
                steps=branch["steps"],
                response_error=branch["max_response_relative"],
                response_unit="dimensionless; case-specific scaling",
                energy_balance=branch["max_energy_balance_relative"],
                momentum_error=branch.get("max_momentum_relative", ""),
                closure_error=branch["max_closure_relative"],
                source="reports/" + packages[case],
                original_classification=data["classification"]))
    write_csv("refinement_summary.csv", rows)
    write_csv("refinement_package_costs.csv", costs)
    assert len(rows) == 15  # 3 line, 9 two-body including time, 3 radial.
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    titles = ["Periodic wave: h and dt coupled", "Two bodies: fixed dt", "Radial MMS: h and dt coupled"]
    for ax, (case, data), title in zip(axes, host.items(), titles):
        branches = [b for b in data["branches"]
                    if case != "two_body" or b["label"] == "body_0_fixed_dt"]
        ax.loglog([b["cells"] for b in branches],
                  [b["max_response_relative"] for b in branches], "o-")
        ax.set(title=title, xlabel="Cells", ylabel="Scaled response error [-]")
        ax.set_xticks([b["cells"] for b in branches],
                      [str(b["cells"]) for b in branches])
        ax.grid(alpha=.25, which="both")
    save(fig, "fig_refinement_response")

    temporal = [b for b in host["two_body"]["branches"] if b["label"] == "fixed_dx_time"]
    d1, d2 = (temporal[0][key] for key in ("time_indicator_cauchy_coarse", "time_indicator_cauchy_fine"))
    # These are differences of error-scalar histories, not solution-field norms.
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.5), layout="constrained")
    axes[0].plot([b["dt_s"] for b in temporal],
                 [b["max_response_relative"] for b in temporal], "o-")
    axes[0].set(xlabel="dt [s]", ylabel="Max scaled response error [-]",
                title="Fixed 16 cells: error plateau")
    axes[1].bar(["Coarse / medium", "Medium / fine"], [d1, d2])
    axes[1].set(ylabel="Error-scalar history indicator [-]",
                title=f"Indicator ratio {d1/d2:.3f}; not a field order")
    for ax in axes:
        ax.grid(axis="y", alpha=.25)
    save(fig, "fig_temporal_indicator")

    real = summary("g008_constrained_real_adapter_20261007_r3")
    fe = real["response_reference_validation"]["fe_comparisons"]
    assert [r["reference_cells"] for r in fe] == [32, 64, 128]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7), layout="constrained")
    for ax, field, ylabel in (
        (axes[1, 0], "velocity_rms", "Velocity RMS error [m/s]"),
        (axes[1, 1], "position_rms", "Position RMS error [um]"),
    ):
        suffix = "_mps" if field == "velocity_rms" else "_m"
        scale = 1 if suffix == "_mps" else 1e6
        for name, color in (("default", ".4"), ("candidate", "#D55E00")):
            ax.plot([r["reference_cells"] for r in fe],
                    [r[name + "_" + field + suffix] * scale for r in fe],
                    "o-", label=name, color=color)
        ax.set(xlabel="FE reference cells", ylabel=ylabel)
        ax.legend(frameon=False)
    axes[0, 0].bar(["Line wave", "Two bodies", "Radial MMS"],
                  [host[name]["branches"][-1 if name != "two_body" else 2]["max_response_relative"]
                   for name in host], color="#298c82")
    axes[0, 0].set(yscale="log", ylabel="Scaled response error [-]",
                   title="Host controls; case-specific norms")
    branches = real["branches"]
    # Use the archived history for an independent read of maximum energy drift.
    hist_path = "reports/g008_constrained_real_adapter_20261007_r3/history.csv"
    payload = (ROOT / hist_path).read_bytes()
    INPUTS[hist_path] = digest(payload)
    history = list(csv.DictReader(payload.decode().splitlines()))
    # Independently recalculate branch maxima from the archived physical history.
    energy = []
    for name in ("default", "candidate"):
        initial = branches[name]["initial"]["physical_energy_J"]
        observed = max(abs(float(r["physical_energy_J"])/initial-1)
                       for r in history if r["branch"] == name)
        expected = branches[name]["max_energy_relative"]
        assert abs(observed-expected) < 1e-14
        energy.append(expected)
    assert len(energy) == 2
    axes[0, 1].bar(["Default", "Candidate"], energy, color=[".4", "#D55E00"])
    axes[0, 1].set(yscale="log", ylabel="Max physical-energy drift [-]",
                   title="G-008: same 2 us window")
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.25)
    save(fig, "fig_contract_response_separation")

    capacity = summary("g010_resolution_observability_20261007/r2")
    result = summary("g010_resolution_observability_route_20261007/r3")
    old = summary("g009_material_map_source_k5_20261007/r1")
    ob = [r for r in capacity["rows"] if r["route"] == "B_observation_capacity"]
    old_response = next(r for r in old["comparison"] if r["branch"] == "material_map")
    new_response = next(r for r in result["comparison"] if r["branch"] == "material_map")
    points = []
    for item, response in zip(ob, [old_response, new_response]):
        points.append(dict(observation_dx_m=item["dx"], rows=item["rows"],
                           columns=item["columns"], rank=item["rank"],
                           condition=item["condition"], position_rms_um=response["position_rms_m"]*1e6,
                           velocity_rms_mps=response["velocity_rms_mps"],
                           interpretation="observation-only change; dynamics fixed"))
    write_csv("observation_capacity_summary.csv", points)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained")
    for ax, key, ylabel in zip(axes,
                               ["condition", "position_rms_um", "velocity_rms_mps"],
                               ["Left-weighted condition number [-]", "Position RMS error [um]",
                                "Velocity RMS error [m/s]"]):
        ax.plot([p["rows"] for p in points], [p[key] for p in points], "o-")
        ax.set(xlabel="Observation rows (98 material DOFs)", ylabel=ylabel)
        ax.set_xticks([98, 198])
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.25)
    save(fig, "fig_observation_capacity")
    g011_audit = g011_evidence()
    axis_annulus_audit = axis_annulus_evidence()
    sem_audit = sem_evidence()
    long_window_audit = long_window_evidence()
    complete_state_audit = complete_state_evidence()
    wall_audit = annular_wall_evidence()
    independent_transfer_audit = independent_transfer_evidence()
    two_body_audit = two_body_evidence()
    two_body_field_audit = two_body_geometry_fields()
    method_audit = method_geometry()
    transfer_partition_audit = transfer_energy_partition()
    replay_cost_audit = replay_costs()
    supplemental_resolution_audit = supplementary_resolution_evidence()
    external_geometry_audit = external_geometry_events()
    g015_audit = g015_field_evidence()
    g016_audit = g016_spatial_controls()
    # Never silently accept results changed during this read-only derivation.
    for relative, sha in INPUTS.items():
        assert digest((ROOT / relative).read_bytes()) == sha, relative
    layout_path = PAPER / "figures/layout_audit.json"
    layout_path.write_text(json.dumps(FIGURE_LAYOUTS, indent=2) + "\n")
    OUTPUTS.append(layout_path)
    manifest = dict(
        schema_version="mpm_energy.refinement_derivation.v15",
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        generator="build_evidence_figures.py; archived data only; no simulation",
        generator_sha256=digest(Path(__file__).read_bytes()),
        source_sha256=INPUTS,
        frozen_source_identities=SOURCE_IDENTITIES,
        derived_files={str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in OUTPUTS},
        audit=dict(host_rows=len(rows), real_history_rows=len(history),
                   temporal_indicator_ratio=d1/d2,
                   g010_velocity_rms_difference_mps=abs(new_response["velocity_rms_mps"]-old_response["velocity_rms_mps"]),
                   g010_raw_classification=result["classification"], g011=g011_audit,
                   axis_annulus=axis_annulus_audit, sem=sem_audit, long_window=long_window_audit,
                   complete_state=complete_state_audit, annular_wall=wall_audit,
                   independent_transfer=independent_transfer_audit, two_body=two_body_audit,
                   two_body_fields=two_body_field_audit, method_geometry=method_audit,
                   transfer_energy_partition=transfer_partition_audit, replay_costs=replay_cost_audit,
                   supplementary_resolution=supplemental_resolution_audit,
                   external_geometry=external_geometry_audit, g015_field_joint=g015_audit,
                   g016_spatial_controls=g016_audit),
        restrictions=["No production validation", "No field temporal order from a scalar history",
                      "No per-resolution cost inferred from whole-package runtime",
                      "G-010 increases observation rows only; not a dynamics refinement",
                      "G-010 r3 raw classification diagnostic_only; handoff negative screening kept separate",
                      "G-011 fixed-material baselines have no production dynamic P2G/G2P",
                      "G-011 lumped P1 uses its own 1 percent physical energy gate; not the consistent P1 1e-8 gate",
                      "Across-jump integral convergence does not reverse original point-supremum failures",
                      "Axis manufactured balance and error to continuous energy have different initial-energy denominators",
                      "Q2 is an independent discretization comparison, not a certified nonlinear reference",
                      "Endpoint comparison against SEM128 is not a full-time or continuum error",
                      "Full-period P1 failure is retained; spectral replay isolates time phase and does not upgrade response",
                      "Complete-state adapter replaces spatial dynamics and is not default MPM validation",
                      "Full-cycle baseline stops early; no endpoint-ratio or performance comparison",
                      "Material spatial refinement differs from background observation refinement",
                      "Rod finite reference specification identity recovered from upstream source archive; no reference certification inferred",
                      "Annular-wall contact is a test-side conservative reference-area penalty model, not default production contact",
                      "Wall response maxima use common 5 us saved times; per-step energy maxima are separate online summary quantities",
                      "Wall FE refinement sensitivity and same-space candidate agreement do not establish a continuum error bound",
                      "Independent transfer experiment is a constructed 1D force-free sensitivity study, not blinded detection or elastic/contact validation",
                      "Frozen-support gather bound does not bound moving-support trajectory error; null-state differences may be harmless in this control",
                      "Spatial d_p panels are kinetic-measure contributions, not dissipation densities or causal proof",
                      "G-014 geometry history is scalar-only; G-015 separately supplies sampled field checks and two time steps",
                      "G-015 field maxima cover 6/7 saved frames; no continuous-time maximum or spatial convergence claim"])
    (PAPER / "refinement_derivation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest["audit"], ensure_ascii=False))


def export_bundle(kind, destination):
    """Package declared inputs; never run a numerical case or follow symlinks.

    Numerical capsules contain source, required inputs and execution instructions.
    The evidence archive contains the larger raw input closure of this generator.
    These are distinct reproducibility levels, not claims of third-party replay.
    """
    files = {}

    def file_digest(path):
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    class HashingReader:
        def __init__(self, stream):
            self.stream = stream
            self.hasher = hashlib.sha256()

        def read(self, size):
            chunk = self.stream.read(size)
            self.hasher.update(chunk)
            return chunk

    def add(path, expected=None):
        path = Path(path)
        if not path.is_relative_to(ROOT) or path.is_symlink() or not path.is_file():
            raise ValueError(f"Invalid bundle input: {path}")
        sha = file_digest(path)
        if expected is not None and sha != expected:
            raise ValueError(f"Changed bundle input: {path}")
        files[str(path.relative_to(ROOT))] = sha

    add(Path(__file__))
    for path in [PAPER / "reproduction/README.md",
                 PAPER / "reproduction/core_cases/environment.json",
                 PAPER / "reproduction/core_replay_comparison.json",
                 PAPER / "run_transfer_audit.py",
                 PAPER / "21_cpm_scope_and_independent_audit.md"]:
        add(path)
    if kind == "numerics":
        for cap in sorted((PAPER / "reproduction/core_cases").iterdir()):
            manifest = cap / "source_manifest.json"
            if not manifest.is_file():
                continue
            add(manifest)
            for relative, sha in json.loads(manifest.read_text())["files"].items():
                add(cap / relative, sha)
            for path in cap.glob("execution_replay_*.json"):
                add(path)
            if (cap / "expected_state_arrays.json").is_file():
                add(cap / "expected_state_arrays.json")
        cap = PAPER / "reproduction/two_body_reference"
        manifest = json.loads((cap / "source_manifest.json").read_text())
        add(cap / "source_manifest.json")
        # The older FE capsule manifest is a flat relative-path/SHA map.
        source_map = manifest.get("source_sha256", manifest.get("files", manifest))
        for relative, sha in source_map.items():
            add(cap / relative, sha)
        add(cap / "README.md")
        for path in (PAPER / "reproduction").glob("*.json"):
            add(path)
    else:
        manifest = json.loads((PAPER / "refinement_derivation_manifest.json").read_text())
        add(PAPER / "refinement_derivation_manifest.json")
        for relative, sha in manifest["source_sha256"].items():
            add(ROOT / relative, sha)
        for relative, sha in manifest["derived_files"].items():
            add(ROOT / relative, sha)
        for path in PAPER.glob("*.md"):
            add(path)
        for path in (PAPER / "output/pdf").glob("*"):
            if path.suffix in (".tex", ".pdf"):
                add(path)
        for revision in ("editorial_r2", "editorial_r3"):
            for path in (PAPER / "reproduction" / revision).glob("*"):
                if path.suffix in (".md", ".json", ".log"):
                    add(path)
        # S8 uses a small frozen execution record, separate from figure inputs.
        # The final release receipt stays outside the archive (no circular hash).
        stage_manifest_path = PAPER / "reproduction/editorial_r9/STAGE_AUDIT_MANIFEST.json"
        stage_manifest = json.loads(stage_manifest_path.read_text())
        add(stage_manifest_path)
        for relative, sha in stage_manifest["files"].items():
            add(ROOT / relative, sha)
        add(PAPER / "reproduction/editorial_r9/STATIC_AUDIT.json")
    destination = Path(destination).resolve()
    if not destination.is_relative_to(PAPER) or destination.exists():
        raise ValueError("Bundle destination must be a new path inside the paper directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(schema="mpm_energy.portable_bundle.v1", kind=kind, files=files,
                    restrictions=["Local reproduction is not third-party reproduction",
                                  "No journal PDFs or publication license included",
                                  "Historical absolute paths in receipts are provenance only"])
    with tarfile.open(destination, "w:gz", compresslevel=1) as archive:
        for relative, sha in sorted(files.items()):
            path = ROOT / relative
            info = tarfile.TarInfo(relative)
            with path.open("rb") as stream:
                info.size, info.mode = os.fstat(stream.fileno()).st_size, 0o644
                reader = HashingReader(stream)
                archive.addfile(info, reader)
                if reader.hasher.hexdigest() != sha or stream.read(1):
                    raise ValueError(f"Input changed during packaging: {relative}")
        payload = (json.dumps(manifest, indent=2) + "\n").encode()
        info = tarfile.TarInfo("BUNDLE_MANIFEST.json")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    receipt = dict(archive=destination.name, sha256=file_digest(destination),
                   bytes=destination.stat().st_size, files=len(files), kind=kind)
    destination.with_suffix(destination.suffix + ".json").write_text(
        json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


def verify_bundle(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    for relative, sha in manifest["files"].items():
        candidate = path.parent / relative
        if (not candidate.resolve().is_relative_to(path.parent)
                or candidate.is_symlink() or digest(candidate.read_bytes()) != sha):
            raise ValueError(f"Bundle integrity mismatch: {relative}")
    print(json.dumps(dict(verified_files=len(manifest["files"]), kind=manifest["kind"])))


def review_pdfs():
    """Typeset the English TeX masters, or Markdown in historical bundles."""
    output = PAPER / "output/pdf"
    output.mkdir(parents=True, exist_ok=True)
    latex_source = PAPER / "latex"
    if (latex_source / "manuscript.tex").exists():
        subprocess.run(["bash", str(latex_source / "build.sh")], check=True)
        for stem in ("manuscript", "supplement"):
            shutil.copy2(latex_source / (stem + ".pdf"),
                         output / ("cpm_" + stem + "_review.pdf"))
            print("Typeset journal figure", stem, flush=True)
        return
    for stem, source in [("manuscript", "24_cpm_english_manuscript.md"),
                         ("supplement", "supplementary_material_en.md")]:
        text = (PAPER / source).read_text()
        # Let long percentage sequences break between values without editing data.
        text = re.sub(r"(?<=%)/(?=\d)", " / ", text)
        # A figure and its caption are one float, avoiding orphaned captions.
        text = re.sub(
            r"!\[[^\]]*\]\((figures/[^)]+)\.png\)\n\nFigure (?:S)?\d+\. ([^\n]+)",
            lambda m: "![" + m[2] + "](" + m[1] + ".pdf){width=100%}", text)
        text = re.sub(r"\n(#{2,3} (?:[1-7](?:\.\d+)? |References|S[1-9](?:\.\d+)? ))",
                      r"\n\\FloatBarrier\n\n\1", text)
        # Reserve space for these short tables, including wrapped headers/captions.
        text = re.sub(r"(?m)^(Table (?:S)?\d+\. [^\n]+)$",
                      r"\\FloatBarrier\n\n\\Needspace{17\\baselineskip}\n\n\1", text)
        text = text.replace("## References\n", "## References\n\n\\fontsize{9}{10.2}\\selectfont\n")
        if stem == "supplement":
            text = text.replace("\\FloatBarrier\n\n## S", "\\clearpage\n\n## S")
            text = text.replace("\\clearpage\n\n## S1 ", "## S1 ", 1)
            text = "\\renewcommand{\\thefigure}{S\\arabic{figure}}\n\n" + text
        with tempfile.TemporaryDirectory(prefix="release-typeset-") as temporary:
            markdown = Path(temporary) / "review.md"
            markdown.write_text(text)
            command = ["pandoc", str(markdown), "--from",
                       "markdown+tex_math_single_backslash+implicit_figures",
                       "--standalone", "--pdf-engine=pdflatex",
                       "--resource-path=" + str(PAPER), "-H", str(output / "review_header.tex")]
            for variable in ["documentclass=article", "papersize=a4", "fontsize=10pt",
                             "geometry:margin=20mm", "fontfamily=mathpazo",
                             "colorlinks=true", "linkcolor=black", "urlcolor=blue"]:
                command.extend(["-V", variable])
            command.extend(["-o", str(output / ("cpm_" + stem + "_review.pdf"))])
            subprocess.run(command, check=True)
        print("Typeset", stem, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-bundle", choices=("numerics", "evidence"))
    parser.add_argument("--bundle-output", type=Path)
    parser.add_argument("--verify-bundle", type=Path)
    parser.add_argument("--review-pdf", action="store_true", help="Typeset English review PDFs; no simulation")
    parser.add_argument("--elastic-evidence", action="store_true", help="Recheck elastic saved states and rebuild the two added figures")
    args = parser.parse_args()
    if args.elastic_evidence:
        elastic_evidence()
    elif args.review_pdf:
        review_pdfs()
    elif args.verify_bundle:
        verify_bundle(args.verify_bundle)
    elif args.export_bundle:
        if args.bundle_output is None:
            parser.error("--bundle-output is required")
        export_bundle(args.export_bundle, args.bundle_output)
    else:
        print("No arguments given; running --elastic-evidence (the only offline-reproducible mode in this release).", flush=True)
        elastic_evidence()


_MANUSCRIPT_AUX = PAPER / "latex" / "build" / "manuscript.aux"


def eq_number(label, fallback):
    """Printed number of a manuscript equation label, read from the build aux.

    Keeps the schematic in step with the manuscript: if the equation order
    changes, rerun the manuscript build and this figure follows the aux file.
    The fallback is used only when no aux file is present.
    """
    try:
        aux = _MANUSCRIPT_AUX.read_text()
    except OSError:
        return fallback
    m = re.search(r"\\newlabel\{" + re.escape(label) + r"\}\{\{([^}]*)\}\{", aux)
    return m.group(1) if m else fallback


def _svg_arrowhead(ex, ey, dx, dy, hl, fill):
    import math
    ang = math.atan2(dy, dx)
    p1x, p1y = ex + hl * math.cos(ang + 2.55), ey + hl * math.sin(ang + 2.55)
    p2x, p2y = ex + hl * math.cos(ang - 2.55), ey + hl * math.sin(ang - 2.55)
    return f'<polygon points="{ex:.1f},{ey:.1f} {p1x:.1f},{p1y:.1f} {p2x:.1f},{p2y:.1f}" fill="{fill}"/>'


def _svg_curved_transfer(x1, y1, cx, cy, x2, y2, color):
    dx, dy = x2 - cx, y2 - cy
    return (
        f'<path d="M {x1:.1f},{y1:.1f} Q {cx:.1f},{cy:.1f} {x2:.1f},{y2:.1f}" '
        f'fill="none" stroke="{color}" stroke-width="1.25" stroke-linecap="round"/>\n    '
        + _svg_arrowhead(x2, y2, dx, dy, 3.8, color)
    )


def _export_native_svg(svg_text, stem, pdf_width_mm=160.0, png_width_px=2400, copy_graphical_abstract=False):
    """Write native SVG and export embedded-font vector PDF + high-res PNG via rsvg-convert."""
    import shutil
    import subprocess
    fig_dir = PAPER / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    svg_path = fig_dir / f"{stem}.svg"
    pdf_path = fig_dir / f"{stem}.pdf"
    png_path = fig_dir / f"{stem}.png"
    svg_path.write_text(svg_text, encoding="utf-8")
    # rsvg-convert interprets -w in 96-dpi CSS pixels for PDF output (160 mm = 604.7244 px -> 453.543 pt).
    css_w = pdf_width_mm / 25.4 * 96.0
    subprocess.run(
        ["rsvg-convert", "-f", "pdf", "-w", f"{css_w:.3f}", "-o", str(pdf_path), str(svg_path)],
        check=True,
    )
    subprocess.run(
        ["rsvg-convert", "-f", "png", "-w", str(int(png_width_px)), "-o", str(png_path), str(svg_path)],
        check=True,
    )
    latex_pdf = PAPER / "latex" / "figures" / f"{stem}.pdf"
    latex_pdf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pdf_path, latex_pdf)
    zh_png = PAPER / "latex" / "build" / "zh_figs" / f"{stem}.png"
    zh_png.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(png_path, zh_png)
    if copy_graphical_abstract:
        ga_png = PAPER / "latex" / "build" / "graphical_abstract.png"
        ga_png.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_path, ga_png)
    return svg_path, pdf_path, png_path


def verification_framework():
    """Minimalist native-SVG schematic: one particle--grid step and four attribution channels.

    Editable vector source for Fig. framework (Fig. 2) and the graphical abstract.
    Aligned to journal schematic density with Okabe-Ito palette and auto-synced equation numbers.
    """
    sans = "'Liberation Sans', 'Noto Sans', 'DejaVu Sans', Helvetica, Arial, sans-serif"
    mathf = "'DejaVu Serif', 'Liberation Serif', 'Times New Roman', serif"

    def panel_accepted(x0, y0, w=96, h=72):
        cw, ch = w / 2, h / 2
        parts = [
            f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="3" fill="#FAFBFD" stroke="#94A3B8" stroke-width="1.0" stroke-dasharray="3.5,2.5"/>',
            f'<line x1="{x0 + cw}" y1="{y0}" x2="{x0 + cw}" y2="{y0 + h}" stroke="#CBD5E1" stroke-width="0.9" stroke-dasharray="3,2.5"/>',
            f'<line x1="{x0}" y1="{y0 + ch}" x2="{x0 + w}" y2="{y0 + ch}" stroke="#CBD5E1" stroke-width="0.9" stroke-dasharray="3,2.5"/>',
        ]
        pts = [(x0 + 20, y0 + 18, 14, -4), (x0 + 66, y0 + 20, 15, 4),
               (x0 + 23, y0 + 54, 13, 5), (x0 + 68, y0 + 52, 14, -3)]
        for px, py, dx, dy in pts:
            ex, ey = px + dx, py + dy
            parts.append(f'<line x1="{px}" y1="{py}" x2="{ex}" y2="{ey}" stroke="#1E293B" stroke-width="1.35" stroke-linecap="round"/>')
            parts.append(_svg_arrowhead(ex, ey, dx, dy, 4.2, "#1E293B"))
            parts.append(f'<circle cx="{px}" cy="{py}" r="4.5" fill="#0072B2" stroke="#FFFFFF" stroke-width="1.0"/>')
        return "\n    ".join(parts)

    def panel_scattered(x0, y0, w=96, h=72):
        cw, ch = w / 2, h / 2
        parts = [
            f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="2" fill="#FFFFFF" stroke="#64748B" stroke-width="1.1"/>',
            f'<line x1="{x0 + cw}" y1="{y0}" x2="{x0 + cw}" y2="{y0 + h}" stroke="#94A3B8" stroke-width="0.95"/>',
            f'<line x1="{x0}" y1="{y0 + ch}" x2="{x0 + w}" y2="{y0 + ch}" stroke="#94A3B8" stroke-width="0.95"/>',
        ]
        for px, py in [(x0 + 20, y0 + 18), (x0 + 23, y0 + 54), (x0 + 68, y0 + 52)]:
            parts.append(f'<circle cx="{px}" cy="{py}" r="3.6" fill="#E2E8F0"/>')
        fp_x, fp_y = x0 + 67, y0 + 21
        corners = [
            (x0 + 56, y0 + 14, x0 + cw + 4, y0 + 4),
            (x0 + 79, y0 + 13, x0 + w - 4, y0 + 4),
            (x0 + 56, y0 + 28, x0 + cw + 4, y0 + ch - 4),
            (x0 + 80, y0 + 28, x0 + w - 4, y0 + ch - 4),
        ]
        for cx, cy, tx, ty in corners:
            parts.append(_svg_curved_transfer(fp_x, fp_y, cx, cy, tx, ty, "#D55E00"))
        parts.append(f'<circle cx="{fp_x}" cy="{fp_y}" r="4.2" fill="#0072B2" stroke="#FFFFFF" stroke-width="0.9"/>')
        active = {(x0 + cw, y0), (x0 + w, y0), (x0 + cw, y0 + ch), (x0 + w, y0 + ch)}
        for gx in (x0, x0 + cw, x0 + w):
            for gy in (y0, y0 + ch, y0 + h):
                if (gx, gy) in active:
                    parts.append(f'<rect x="{gx - 3.6}" y="{gy - 3.6}" width="7.2" height="7.2" rx="1" fill="#FDF2E9" stroke="#D55E00" stroke-width="1.3"/>')
                else:
                    parts.append(f'<rect x="{gx - 2.6}" y="{gy - 2.6}" width="5.2" height="5.2" rx="0.8" fill="#FFFFFF" stroke="#94A3B8" stroke-width="0.9"/>')
        return "\n    ".join(parts)

    def panel_forced(x0, y0, w=96, h=72):
        cw, ch = w / 2, h / 2
        parts = [
            f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="2" fill="#FFFFFF" stroke="#64748B" stroke-width="1.1"/>',
            f'<line x1="{x0 + cw}" y1="{y0}" x2="{x0 + cw}" y2="{y0 + h}" stroke="#94A3B8" stroke-width="0.95"/>',
            f'<line x1="{x0}" y1="{y0 + ch}" x2="{x0 + w}" y2="{y0 + ch}" stroke="#94A3B8" stroke-width="0.95"/>',
        ]
        for px, py in [(x0 + 20, y0 + 18), (x0 + 67, y0 + 21), (x0 + 23, y0 + 54), (x0 + 68, y0 + 52)]:
            parts.append(f'<circle cx="{px}" cy="{py}" r="3.4" fill="#E2E8F0"/>')
        nodes = [
            (x0 + cw, y0, 11, 3, 15, -3),
            (x0 + cw, y0 + ch, 12, 2, 16, -4),
            (x0 + w, y0 + ch, 6, -1, 8, -4),
            (x0 + cw, y0 + h, 11, 3, 15, -1),
            (x0, y0 + ch, 10, 2, 14, -2),
        ]
        active = {(nx, ny) for nx, ny, *_ in nodes}
        for nx, ny, dx0, dy0, dx1, dy1 in nodes:
            parts.append(f'<line x1="{nx}" y1="{ny}" x2="{nx + dx0}" y2="{ny + dy0}" stroke="#CBD5E1" stroke-width="1.2" stroke-dasharray="2.5,2"/>')
            ex, ey = nx + dx1, ny + dy1
            parts.append(f'<line x1="{nx}" y1="{ny}" x2="{ex}" y2="{ey}" stroke="#007A58" stroke-width="1.45" stroke-linecap="round"/>')
            parts.append(_svg_arrowhead(ex, ey, dx1, dy1, 4.0, "#007A58"))
        for gx in (x0, x0 + cw, x0 + w):
            for gy in (y0, y0 + ch, y0 + h):
                if (gx, gy) in active:
                    parts.append(f'<rect x="{gx - 3.6}" y="{gy - 3.6}" width="7.2" height="7.2" rx="1" fill="#EAF7F3" stroke="#009E73" stroke-width="1.3"/>')
                else:
                    parts.append(f'<rect x="{gx - 2.6}" y="{gy - 2.6}" width="5.2" height="5.2" rx="0.8" fill="#FFFFFF" stroke="#94A3B8" stroke-width="0.9"/>')
        return "\n    ".join(parts)

    def panel_next(x0, y0, w=96, h=72):
        cw, ch = w / 2, h / 2
        parts = [
            f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="3" fill="#FAFBFD" stroke="#94A3B8" stroke-width="1.0" stroke-dasharray="3.5,2.5"/>',
            f'<line x1="{x0 + cw}" y1="{y0}" x2="{x0 + cw}" y2="{y0 + h}" stroke="#CBD5E1" stroke-width="0.9" stroke-dasharray="3,2.5"/>',
            f'<line x1="{x0}" y1="{y0 + ch}" x2="{x0 + w}" y2="{y0 + ch}" stroke="#CBD5E1" stroke-width="0.9" stroke-dasharray="3,2.5"/>',
        ]
        cnx, cny = x0 + cw, y0 + ch
        pairs = [
            (x0 + 20, y0 + 18, x0 + 27, y0 + 16, 13, -3),
            (x0 + 66, y0 + 20, x0 + 73, y0 + 18, 13, -2),
            (x0 + 23, y0 + 54, x0 + 30, y0 + 52, 13, 1),
            (x0 + 68, y0 + 52, x0 + 75, y0 + 50, 13, -3),
        ]
        parts.append(_svg_curved_transfer(cnx, cny, x0 + 40, y0 + 26, x0 + 31, y0 + 19, "#D55E00"))
        parts.append(_svg_curved_transfer(cnx, cny, x0 + 62, y0 + 25, x0 + 69, y0 + 20, "#D55E00"))
        parts.append(f'<rect x="{cnx - 3.2}" y="{cny - 3.2}" width="6.4" height="6.4" rx="1" fill="#FDF2E9" stroke="#D55E00" stroke-width="1.1"/>')
        for ox, oy, px, py, dx, dy in pairs:
            parts.append(f'<circle cx="{ox}" cy="{oy}" r="3.2" fill="none" stroke="#CBD5E1" stroke-width="1.0" stroke-dasharray="2,1.5"/>')
            ex, ey = px + dx, py + dy
            parts.append(f'<line x1="{px}" y1="{py}" x2="{ex}" y2="{ey}" stroke="#1E293B" stroke-width="1.3" stroke-linecap="round"/>')
            parts.append(_svg_arrowhead(ex, ey, dx, dy, 4.0, "#1E293B"))
            parts.append(f'<circle cx="{px}" cy="{py}" r="4.5" fill="#B55B90" stroke="#FFFFFF" stroke-width="1.0"/>')
        return "\n    ".join(parts)

    eq_var = eq_number("eq:particle-variance", "8")
    eq_norm = eq_number("eq:time-norm", "9")
    eq_tr = eq_number("eq:transfer-balance", "17")
    eq_wu = eq_number("eq:elastic-transfer-balance", "19")

    # Table 6 Taylor-impact baseline percentages (% of K_0, h = 0.20 mm)
    # Larger font sizes (13.5-15.5 px labels, 18.5-19.5 px core formulas -> 7.5-10.5 pt printed at 390.5 pt linewidth)
    bar_x0, bar_w = 64, 344
    apic_wp_w, apic_dtr_w = bar_w * 0.9741, bar_w * 0.0214
    pic_wp_w, pic_dtr_w = bar_w * 0.4376, bar_w * 0.5498

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 508" width="800" height="508"
     role="img" aria-labelledby="fig2-framework-title fig2-framework-desc">
  <title id="fig2-framework-title">Decoupled verification channels attached to one particle-grid step</title>
  <desc id="fig2-framework-desc">Minimalist schematic of one MPM time step from accepted state through P2G scatter, grid force update, and G2P gather to the next accepted state, linked orthogonally to four independent diagnostic probes and the Section 6 Taylor-bar energy partition comparing APIC, PIC, and projection wall.</desc>

  <defs>
    <marker id="arrow-ink" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">
      <polygon points="0 0, 8 3, 0 6" fill="#334155"/>
    </marker>
    <marker id="arrow-c1" markerWidth="7" markerHeight="5.5" refX="6.2" refY="2.75" orient="auto">
      <polygon points="0 0, 7 2.75, 0 5.5" fill="#0072B2"/>
    </marker>
    <marker id="arrow-c2" markerWidth="7" markerHeight="5.5" refX="6.2" refY="2.75" orient="auto">
      <polygon points="0 0, 7 2.75, 0 5.5" fill="#D55E00"/>
    </marker>
    <marker id="arrow-c3" markerWidth="7" markerHeight="5.5" refX="6.2" refY="2.75" orient="auto">
      <polygon points="0 0, 7 2.75, 0 5.5" fill="#009E73"/>
    </marker>
    <marker id="arrow-c4" markerWidth="7" markerHeight="5.5" refX="6.2" refY="2.75" orient="auto">
      <polygon points="0 0, 7 2.75, 0 5.5" fill="#B55B90"/>
    </marker>

    <clipPath id="clip-p1"><rect x="12" y="216" width="184" height="128" rx="5"/></clipPath>
    <clipPath id="clip-p2"><rect x="208" y="216" width="184" height="128" rx="5"/></clipPath>
    <clipPath id="clip-p3"><rect x="404" y="216" width="184" height="128" rx="5"/></clipPath>
    <clipPath id="clip-p4"><rect x="600" y="216" width="188" height="128" rx="5"/></clipPath>

    <clipPath id="clip-bar-apic"><rect x="{bar_x0}" y="428" width="{bar_w}" height="24" rx="2.5"/></clipPath>
    <clipPath id="clip-bar-pic"><rect x="{bar_x0}" y="462" width="{bar_w}" height="24" rx="2.5"/></clipPath>
  </defs>

  <rect width="800" height="508" fill="#FFFFFF"/>

  <g id="connectors">
    <line x1="152" y1="80" x2="232" y2="80" stroke="#334155" stroke-width="1.7" marker-end="url(#arrow-ink)"/>
    <line x1="360" y1="80" x2="440" y2="80" stroke="#334155" stroke-width="1.7" marker-end="url(#arrow-ink)"/>
    <line x1="568" y1="80" x2="648" y2="80" stroke="#334155" stroke-width="1.7" marker-end="url(#arrow-ink)"/>

    <line x1="88" y1="164" x2="88" y2="214" stroke="#0072B2" stroke-width="1.5" marker-end="url(#arrow-c1)"/>

    <path d="M 192,80 V 180 Q 192,188 200,188 H 292 Q 300,188 300,196 V 214"
          fill="none" stroke="#D55E00" stroke-width="1.5" marker-end="url(#arrow-c2)"/>
    <circle cx="192" cy="80" r="3.0" fill="#D55E00"/>

    <line x1="608" y1="80" x2="608" y2="106" stroke="#D55E00" stroke-width="1.3" stroke-dasharray="3,2.5"/>
    <circle cx="608" cy="80" r="3.0" fill="#D55E00"/>

    <path d="M 400,80 V 180 Q 400,188 408,188 H 488 Q 496,188 496,196 V 214"
          fill="none" stroke="#009E73" stroke-width="1.5" marker-end="url(#arrow-c3)"/>
    <circle cx="400" cy="80" r="3.0" fill="#009E73"/>

    <line x1="712" y1="164" x2="712" y2="214" stroke="#B55B90" stroke-width="1.5" marker-end="url(#arrow-c4)"/>
  </g>

  <g id="operator-labels">
    <text x="192" y="64" text-anchor="middle" font-family="{sans}" font-size="14.2" font-weight="600" fill="#AD4900">P2G<tspan dx="3">(</tspan><tspan font-family="{mathf}" font-style="italic">S</tspan><tspan>)</tspan></text>
    <text x="400" y="64" text-anchor="middle" font-family="{sans}" font-size="14.2" font-weight="600" fill="#007554">Force<tspan dx="3" font-family="{mathf}" font-style="italic">f</tspan><tspan font-family="{mathf}" font-style="italic" font-size="10.2" dy="2.5">i</tspan></text>
    <text x="608" y="64" text-anchor="middle" font-family="{sans}" font-size="14.2" font-weight="600" fill="#AD4900">G2P</text>

    <circle cx="608" cy="118" r="11" fill="#FDF2E9" stroke="#D55E00" stroke-width="1.2"/>
    <text x="608" y="122.5" text-anchor="middle" font-family="{sans}" font-size="12.5" font-weight="700" fill="#AD4900">2</text>
  </g>

  <g id="physical-stages">
    <text x="88" y="28" text-anchor="middle" font-family="{sans}" font-size="14.8" font-weight="600" fill="#1E293B">Accepted state</text>
    {panel_accepted(40, 44)}
    <text x="88" y="146" text-anchor="middle" font-family="{mathf}" font-size="13.5" fill="#1E293B"><tspan font-style="italic">Q</tspan><tspan font-style="italic" font-size="9.5" dy="2.6">n</tspan><tspan dy="-2.6" dx="2">=</tspan><tspan dx="2">(</tspan><tspan font-style="italic">x</tspan><tspan>,</tspan><tspan dx="1.8" font-style="italic">v</tspan><tspan>,</tspan><tspan dx="1.8" font-style="italic">C</tspan><tspan>,</tspan><tspan dx="1.8" font-style="italic">F</tspan><tspan>,</tspan><tspan dx="1.8" font-style="italic">F</tspan><tspan font-style="italic" font-size="9.5" dy="2.6">&#x03B8;</tspan><tspan dy="-2.6">,</tspan><tspan dx="1.8" font-style="italic">&#x03C7;</tspan><tspan>)</tspan></text>

    <text x="296" y="28" text-anchor="middle" font-family="{sans}" font-size="14.8" font-weight="600" fill="#1E293B">Scattered grid</text>
    {panel_scattered(248, 44)}
    <text x="296" y="146" text-anchor="middle" font-family="{mathf}" font-size="13.8" fill="#1E293B"><tspan font-style="italic">y</tspan><tspan font-style="italic" font-size="9.5" dy="2.8">i</tspan><tspan font-size="9.5" dy="-7.5" dx="-2.5">&#x2212;</tspan><tspan dy="4.7" dx="2.4">=</tspan><tspan dx="2.4" font-style="italic">m</tspan><tspan font-style="italic" font-size="9.5" dy="2.8">i</tspan><tspan font-size="9.0" dy="-7.5" dx="-2.5">&#x2212;1</tspan><tspan dy="4.7" dx="2.4">&#x03A3;</tspan><tspan font-style="italic" font-size="9.2" dy="2.8">p</tspan><tspan dy="-2.8" dx="1.8" font-style="italic">m</tspan><tspan font-style="italic" font-size="9.2" dy="2.8">p</tspan><tspan dy="-2.8" dx="1.6" font-style="italic">w</tspan><tspan font-style="italic" font-size="9.2" dy="2.8">ip</tspan><tspan dy="-2.8" dx="1.6" font-style="italic">u</tspan><tspan font-style="italic" font-size="9.2" dy="2.8">ip</tspan></text>

    <text x="504" y="28" text-anchor="middle" font-family="{sans}" font-size="14.8" font-weight="600" fill="#1E293B">Forced grid</text>
    {panel_forced(456, 44)}
    <text x="504" y="146" text-anchor="middle" font-family="{mathf}" font-size="14.0" fill="#1E293B"><tspan font-style="italic">y</tspan><tspan font-style="italic" font-size="9.8" dy="2.8">i</tspan><tspan font-size="9.8" dy="-7.6" dx="-2.6">+</tspan><tspan dy="4.8" dx="2.4">=</tspan><tspan dx="2.4" font-style="italic">y</tspan><tspan font-style="italic" font-size="9.8" dy="2.8">i</tspan><tspan font-size="9.8" dy="-7.6" dx="-2.6">&#x2212;</tspan><tspan dy="4.8" dx="2.4">+</tspan><tspan dx="2.4">&#x0394;</tspan><tspan font-style="italic">t</tspan><tspan dx="2" font-style="italic">f</tspan><tspan font-style="italic" font-size="9.8" dy="2.8">i</tspan><tspan dy="-2.8" dx="1.8">/</tspan><tspan dx="1.8" font-style="italic">m</tspan><tspan font-style="italic" font-size="9.8" dy="2.8">i</tspan></text>

    <text x="712" y="28" text-anchor="middle" font-family="{sans}" font-size="14.8" font-weight="600" fill="#1E293B">Next state</text>
    {panel_next(664, 44)}
    <text x="712" y="146" text-anchor="middle" font-family="{mathf}" font-size="15.2" fill="#1E293B"><tspan font-style="italic">Q</tspan><tspan font-style="italic" font-size="10.4" dy="2.8">n</tspan><tspan font-size="10.4">+1</tspan></text>
  </g>

  <g id="probe-cards">
    <rect x="12" y="216" width="184" height="128" rx="5" fill="#FFFFFF"/>
    <g clip-path="url(#clip-p1)"><rect x="12" y="216" width="184" height="4" fill="#0072B2"/></g>
    <rect x="12" y="216" width="184" height="128" rx="5" fill="none" stroke="#CBD5E1" stroke-width="1.1"/>
    <text x="104" y="247" text-anchor="middle" font-family="{sans}" font-size="14.6" font-weight="700" fill="#1E293B"><tspan fill="#005A8D">1</tspan><tspan dx="4" fill="#94A3B8">&#x00B7;</tspan><tspan dx="4">Measure bias</tspan></text>
    <text x="104" y="291" text-anchor="middle" font-family="{mathf}" font-size="18.8" fill="#1E293B"><tspan font-style="italic">D</tspan><tspan font-style="italic" font-size="12.5" dy="3.5">K</tspan><tspan dy="-3.5" dx="3.6">=</tspan><tspan dx="3.6" font-style="italic">K</tspan><tspan font-style="italic" font-size="12.5" dy="3.5">c</tspan><tspan dy="-3.5" dx="3.6">&#x2212;</tspan><tspan dx="3.6" font-style="italic">K</tspan><tspan font-style="italic" font-size="12.5" dy="3.5">p</tspan></text>
    <text x="104" y="328" text-anchor="middle" font-family="{sans}" font-size="13.2" fill="#64748B">Eq. ({eq_var}) &#x00B7; &#x00A7;4.4</text>

    <rect x="208" y="216" width="184" height="128" rx="5" fill="#FFFFFF"/>
    <g clip-path="url(#clip-p2)"><rect x="208" y="216" width="184" height="4" fill="#D55E00"/></g>
    <rect x="208" y="216" width="184" height="128" rx="5" fill="none" stroke="#CBD5E1" stroke-width="1.1"/>
    <text x="300" y="247" text-anchor="middle" font-family="{sans}" font-size="14.6" font-weight="700" fill="#1E293B"><tspan fill="#AD4900">2</tspan><tspan dx="4" fill="#94A3B8">&#x00B7;</tspan><tspan dx="4">Transfer loss</tspan></text>
    <text x="300" y="291" text-anchor="middle" font-family="{mathf}" font-size="18.6" fill="#1E293B"><tspan>&#x2212;</tspan><tspan font-style="italic">L</tspan><tspan font-style="italic" font-size="12.2" dy="3.5">s</tspan><tspan dy="-3.5" dx="3.2">&#x2212;</tspan><tspan dx="3.2" font-style="italic">L</tspan><tspan font-style="italic" font-size="12.2" dy="3.5">f</tspan><tspan dy="-3.5" dx="3.2">&#x2212;</tspan><tspan dx="3.2">&#x0394;</tspan><tspan font-style="italic">K</tspan><tspan font-style="italic" font-size="12.2" dy="3.5">a</tspan></text>
    <text x="300" y="328" text-anchor="middle" font-family="{sans}" font-size="13.2" fill="#64748B">Eq. ({eq_tr}) &#x00B7; &#x00A7;5.2</text>

    <rect x="404" y="216" width="184" height="128" rx="5" fill="#FFFFFF"/>
    <g clip-path="url(#clip-p3)"><rect x="404" y="216" width="184" height="4" fill="#009E73"/></g>
    <rect x="404" y="216" width="184" height="128" rx="5" fill="none" stroke="#CBD5E1" stroke-width="1.1"/>
    <text x="496" y="247" text-anchor="middle" font-family="{sans}" font-size="14.6" font-weight="700" fill="#1E293B"><tspan fill="#007554">3</tspan><tspan dx="4" fill="#94A3B8">&#x00B7;</tspan><tspan dx="4">Force&#x2013;storage</tspan></text>
    <text x="496" y="291" text-anchor="middle" font-family="{mathf}" font-size="18.6" fill="#1E293B"><tspan font-style="italic">R</tspan><tspan font-style="italic" font-size="11.6" dy="3.5">WU</tspan><tspan dy="-3.5" dx="3.4">=</tspan><tspan dx="3.4" font-style="italic">W</tspan><tspan font-style="italic" font-size="12.2" dy="3.5">g</tspan><tspan dy="-3.5" dx="3.4">+</tspan><tspan dx="3.4">&#x0394;</tspan><tspan font-style="italic">U</tspan></text>
    <text x="496" y="328" text-anchor="middle" font-family="{sans}" font-size="13.2" fill="#64748B">Eq. ({eq_wu}) &#x00B7; &#x00A7;5.3</text>

    <rect x="600" y="216" width="188" height="128" rx="5" fill="#FFFFFF"/>
    <g clip-path="url(#clip-p4)"><rect x="600" y="216" width="188" height="4" fill="#B55B90"/></g>
    <rect x="600" y="216" width="188" height="128" rx="5" fill="none" stroke="#CBD5E1" stroke-width="1.1"/>
    <text x="694" y="247" text-anchor="middle" font-family="{sans}" font-size="14.4" font-weight="700" fill="#1E293B"><tspan fill="#8F3D6E">4</tspan><tspan dx="3.5" fill="#94A3B8">&#x00B7;</tspan><tspan dx="3.5">State &amp; response</tspan></text>
    <text x="694" y="291" text-anchor="middle" font-family="{mathf}" font-size="17.8" fill="#1E293B"><tspan font-style="italic">y</tspan><tspan dx="3">=</tspan><tspan dx="3" font-style="italic">Sq</tspan><tspan dx="9" fill="#CBD5E1">|</tspan><tspan dx="9" font-style="italic">e</tspan><tspan font-style="italic" font-size="11.4" dy="3.8">L</tspan><tspan font-style="italic" font-size="8.6" dy="2.4">t</tspan><tspan font-size="8.6" dy="-7.0" dx="-3.8">2</tspan></text>
    <text x="694" y="328" text-anchor="middle" font-family="{sans}" font-size="13.0" fill="#64748B">&#x00A7;2.1 &#x00B7; Eq. ({eq_norm}) &#x00B7; &#x00A7;4&#x2013;5</text>
  </g>

  <g id="taylor-ledger">
    <line x1="12" y1="368" x2="788" y2="368" stroke="#CBD5E1" stroke-width="1.0"/>

    <text x="12" y="399" font-family="{sans}" font-size="14.2" font-weight="700" fill="#1E293B">&#x00A7;6 Ledger:<tspan dx="8" font-family="{mathf}" font-weight="400" font-size="15.2" font-style="italic">K</tspan><tspan font-family="{mathf}" font-weight="400" font-size="15.2" dx="2.6">+</tspan><tspan font-family="{mathf}" font-weight="400" font-size="15.2" dx="2.6" font-style="italic">K</tspan><tspan font-family="{mathf}" font-weight="400" font-style="italic" font-size="10.4" dy="3">a</tspan><tspan font-family="{mathf}" font-weight="400" font-size="15.2" dy="-3" dx="2.6">+</tspan><tspan font-family="{mathf}" font-weight="400" font-size="15.2" dx="2.6" font-style="italic">U</tspan><tspan font-family="{mathf}" font-weight="400" font-size="15.2" dx="2.6">+</tspan><tspan font-family="{mathf}" font-weight="400" font-size="15.2" dx="2.6" font-style="italic">W</tspan><tspan font-family="{mathf}" font-weight="400" font-style="italic" font-size="10.4" dy="3">p</tspan><tspan font-family="{mathf}" font-weight="400" font-size="15.2" dy="-3" dx="2.6">+</tspan><tspan font-family="{mathf}" font-weight="400" font-size="15.2" dx="2.6" font-style="italic">D</tspan><tspan font-family="{mathf}" font-weight="400" font-size="10.2" dy="3">tr</tspan><tspan font-family="{mathf}" font-weight="400" font-size="15.2" dy="-3" dx="2.6">+</tspan><tspan font-family="{mathf}" font-weight="400" font-size="15.2" dx="2.6" font-style="italic">L</tspan><tspan font-family="{mathf}" font-weight="400" font-size="10.2" dy="3">proj</tspan><tspan font-family="{mathf}" font-weight="400" font-size="15.2" dy="-3" dx="3.2">=</tspan><tspan font-family="{mathf}" font-weight="400" font-size="15.2" dx="3.2" font-style="italic">K</tspan><tspan font-family="{mathf}" font-weight="400" font-size="10.2" dy="3">0</tspan><tspan font-family="{mathf}" font-weight="400" font-size="15.2" dy="-3" dx="2.6">+</tspan><tspan font-family="{mathf}" font-weight="400" font-size="15.2" dx="2.6" font-style="italic">R</tspan><tspan font-family="{mathf}" font-weight="400" font-style="italic" font-size="10.2" dy="3">WU</tspan></text>
    <text x="788" y="399" text-anchor="end" font-family="{sans}" font-size="13.2" fill="#64748B">Taylor bar (Cu, 190 m/s; penalty)</text>

    <text x="54" y="445" text-anchor="end" font-family="{sans}" font-size="14.5" font-weight="700" fill="#1E293B">APIC</text>
    <g clip-path="url(#clip-bar-apic)">
      <rect x="{bar_x0}" y="428" width="{bar_w}" height="24" fill="#E2E8F0"/>
      <rect x="{bar_x0}" y="428" width="{apic_wp_w:.1f}" height="24" fill="#009E73"/>
      <rect x="{bar_x0 + apic_wp_w:.1f}" y="428" width="{apic_dtr_w:.1f}" height="24" fill="#D55E00"/>
    </g>
    <rect x="{bar_x0}" y="428" width="{bar_w}" height="24" rx="2.5" fill="none" stroke="#94A3B8" stroke-width="0.7"/>
    <text x="{bar_x0 + apic_wp_w / 2:.1f}" y="444.5" text-anchor="middle" font-family="{sans}" font-size="13.5" font-weight="600" fill="#FFFFFF">97.4%<tspan dx="3.5" font-family="{mathf}" font-style="italic">W</tspan><tspan font-family="{mathf}" font-style="italic" font-size="9.8" dy="2.5">p</tspan></text>
    <text x="420" y="445" font-family="{sans}" font-size="13.8" fill="#1E293B"><tspan font-weight="700" fill="#007554">2.70% error</tspan><tspan dx="6" fill="#94A3B8">&#x00B7;</tspan><tspan dx="6" fill="#475569">2.1%</tspan><tspan dx="2.5" font-family="{mathf}" font-style="italic" fill="#475569">D</tspan><tspan font-family="{mathf}" font-size="9.8" dy="2.5" fill="#475569">tr</tspan></text>

    <text x="54" y="479" text-anchor="end" font-family="{sans}" font-size="14.5" font-weight="700" fill="#1E293B">PIC</text>
    <g clip-path="url(#clip-bar-pic)">
      <rect x="{bar_x0}" y="462" width="{bar_w}" height="24" fill="#E2E8F0"/>
      <rect x="{bar_x0}" y="462" width="{pic_wp_w:.1f}" height="24" fill="#009E73"/>
      <rect x="{bar_x0 + pic_wp_w:.1f}" y="462" width="{pic_dtr_w:.1f}" height="24" fill="#D55E00"/>
    </g>
    <rect x="{bar_x0}" y="462" width="{bar_w}" height="24" rx="2.5" fill="none" stroke="#94A3B8" stroke-width="0.7"/>
    <text x="{bar_x0 + pic_wp_w / 2:.1f}" y="478.5" text-anchor="middle" font-family="{sans}" font-size="13.5" font-weight="600" fill="#FFFFFF">43.8%<tspan dx="3.5" font-family="{mathf}" font-style="italic">W</tspan><tspan font-family="{mathf}" font-style="italic" font-size="9.8" dy="2.5">p</tspan></text>
    <text x="{bar_x0 + pic_wp_w + pic_dtr_w / 2:.1f}" y="478.5" text-anchor="middle" font-family="{sans}" font-size="13.5" font-weight="600" fill="#FFFFFF">55.0%<tspan dx="3.5" font-family="{mathf}" font-style="italic">D</tspan><tspan font-family="{mathf}" font-size="9.8" dy="2.5">tr</tspan></text>
    <text x="420" y="479" font-family="{sans}" font-size="13.8" fill="#1E293B"><tspan font-weight="700" fill="#AD4900">19.95% error</tspan></text>

    <line x1="598" y1="426" x2="598" y2="488" stroke="#CBD5E1" stroke-width="1.0"/>
    <text x="610" y="445" font-family="{sans}" font-size="13.8" font-weight="700" fill="#005A8D">Projection wall</text>
    <text x="610" y="477" font-family="{sans}" font-size="13.2" fill="#475569"><tspan font-family="{mathf}" font-style="italic" fill="#1E293B">L</tspan><tspan font-family="{mathf}" font-size="9.4" dy="2.5" fill="#1E293B">wall</tspan><tspan dy="-2.5" dx="2.5" fill="#1E293B">= 2.82%</tspan><tspan dx="5" fill="#94A3B8">&#x00B7;</tspan><tspan dx="5">3.72% err.</tspan></text>
  </g>
</svg>
'''
    _export_native_svg(svg, "fig_verification_framework", pdf_width_mm=160.0,
                       png_width_px=2400, copy_graphical_abstract=False)
    print("wrote fig_verification_framework (native SVG -> PDF/PNG)", flush=True)


def graphical_abstract():
    """Standalone minimalist non-card Graphical Abstract (native SVG -> PDF/PNG).

    Layout (viewBox 1000 x 400 -> 2500 x 1000 px PNG, exact 2.5:1 ratio for
    journal display format (5 x 13 cm); ~38 words total, zero redundant metrics):
      Left   - True 1:1 axisymmetric Taylor-bar silhouettes (APIC vs PIC + Exp.)
      Center - Open Sankey ribbon split from K0 into 5 channels (1-line labels)
      Right  - Full-height elastic MPM time-step reversal (X-crossing) + takeaway
    """
    import csv
    import subprocess
    import sys

    tdir = PAPER / "experiments" / "taylor_impact"
    if str(tdir) not in sys.path:
        sys.path.insert(0, str(tdir))
    import make_fig13 as m13

    z_apic, r_apic = m13.load_profile(m13.BASE)
    z_pic, r_pic = m13.load_profile(m13.PIC)

    elastic_rows = {}
    with (PAPER / "data_elastic_mpm_refinement.csv").open() as fh:
        for row in csv.DictReader(fh):
            if int(row["n"]) == 64:
                elastic_rows[int(row["steps"])] = row
    steps_seq = [256, 512, 1024]
    e_loss = [abs(float(elastic_rows[s]["final_physical_relative_change"])) * 100.0 for s in steps_seq]
    v_err = [float(elastic_rows[s]["velocity_L2_time"]) * 1e4 for s in steps_seq]

    sans = "Liberation Sans, DejaVu Sans, Arial, Helvetica, sans-serif"
    mathf = "DejaVu Serif, Georgia, Times New Roman, serif"

    # --- Left panel (x in [24, 296]): true 1:1 Taylor-bar silhouettes ---
    wall_x = 46.0
    cy = 188.0
    sc = 9.0  # L0=25.4 mm -> 228.6 px; R_max=6.79 mm -> 61.1 px

    def sym_poly_path(z_arr, r_arr, step=4):
        idx = list(range(0, len(z_arr), step))
        if idx[-1] != len(z_arr) - 1:
            idx.append(len(z_arr) - 1)
        upper = [(wall_x + float(z_arr[i]) * sc, cy - float(r_arr[i]) * sc) for i in idx]
        lower = [(wall_x + float(z_arr[i]) * sc, cy + float(r_arr[i]) * sc) for i in reversed(idx)]
        pts = upper + lower
        parts = [f"M {pts[0][0]:.1f},{pts[0][1]:.1f}"] + [f"L {x:.1f},{y:.1f}" for x, y in pts[1:]] + ["Z"]
        return " ".join(parts)

    apic_path = sym_poly_path(z_apic, r_apic, step=4)
    pic_path = sym_poly_path(z_pic, r_pic, step=4)
    init_w = 25.4 * sc
    init_r = 3.8 * sc
    exp_L_x = wall_x + 16.2 * sc
    exp_D_r = 6.75 * sc
    exp_W_x = wall_x + 5.08 * sc
    exp_W_r = 5.05 * sc

    hatch = [
        f'<line x1="34" y1="{hy + 8}" x2="46" y2="{hy}" stroke="#94A3B8" stroke-width="1.0"/>'
        for hy in range(106, 272, 11)
    ]
    hatch_svg = "\n    ".join(hatch)

    # --- Center panel (x in [320, 686]): open Sankey split (1-line labels only) ---
    x0, x1 = 360.0, 456.0
    xm = (x0 + x1) / 2.0
    # Source stack y in [124, 250] (height 126 px) -> 5 seamless bands
    bands = [
        # (src_h, dst_yc, dst_h, color, title_col, title, sym_svg, stat_svg)
        (44.0, 92.0, 36.0, "#009E73", "#007554",
         "Plastic work",
         f'<tspan font-family="{mathf}" font-style="italic">W</tspan><tspan font-family="{mathf}" font-style="italic" font-size="10.2" dy="2.5">p</tspan><tspan dy="-2.5"></tspan>',
         '<tspan font-weight="700" fill="#007554">97.4%</tspan><tspan dx="4" fill="#64748B">(APIC)</tspan>'),
        (36.0, 146.0, 30.0, "#D55E00", "#C2410C",
         "Transfer loss",
         f'<tspan font-family="{mathf}" font-style="italic">D</tspan><tspan font-family="{mathf}" font-size="10.0" dy="2.5">tr</tspan><tspan dy="-2.5"></tspan>',
         '<tspan font-weight="700" fill="#C2410C">55.0%</tspan><tspan dx="4" fill="#64748B">(PIC)</tspan>'),
        (18.0, 198.0, 16.0, "#0072B2", "#005A8D",
         "Wall projection",
         f'<tspan font-family="{mathf}" font-style="italic">L</tspan><tspan font-family="{mathf}" font-size="10.0" dy="2.5">wall</tspan><tspan dy="-2.5"></tspan>',
         '<tspan font-weight="700" fill="#005A8D">2.82%</tspan>'),
        (14.0, 246.0, 12.0, "#B55B90", "#8F3D6E",
         "Work&#x2013;storage",
         f'<tspan font-family="{mathf}" font-style="italic">R</tspan><tspan font-family="{mathf}" font-style="italic" font-size="10.0" dy="2.5">WU</tspan><tspan dy="-2.5"></tspan>',
         '<tspan font-weight="700" fill="#8F3D6E">&#x2212;0.30%</tspan>'),
        (14.0, 294.0, 12.0, "#64748B", "#334155",
         "Measure bias",
         f'<tspan font-family="{mathf}" font-style="italic">D</tspan><tspan font-family="{mathf}" font-style="italic" font-size="10.0" dy="2.5">K</tspan><tspan dy="-2.5"></tspan>',
         '<tspan fill="#64748B">exact</tspan>'),
    ]
    ribbon_svgs, label_svgs = [], []
    y_cur = 124.0
    for sh, dyc, dh, col, tcol, title, sym_s, stat_s in bands:
        sy0, sy1 = y_cur, y_cur + sh
        y_cur += sh
        dy0, dy1 = dyc - dh / 2.0, dyc + dh / 2.0
        d_path = (
            f"M {x0:.1f},{sy0:.1f} "
            f"C {xm:.1f},{sy0:.1f} {xm:.1f},{dy0:.1f} {x1:.1f},{dy0:.1f} "
            f"L {x1:.1f},{dy1:.1f} "
            f"C {xm:.1f},{dy1:.1f} {xm:.1f},{sy1:.1f} {x0:.1f},{sy1:.1f} Z"
        )
        ribbon_svgs.append(
            f'<path d="{d_path}" fill="{col}" fill-opacity="0.24" stroke="{col}" stroke-width="0.95" stroke-opacity="0.50"/>'
        )
        ribbon_svgs.append(
            f'<rect x="{x1:.1f}" y="{dy0:.1f}" width="6" height="{dh:.1f}" rx="2" fill="{col}"/>'
        )
        # Clean 1-line layout: channel name + symbol on left, bold metric right-aligned
        label_svgs.append(
            f'<text x="470" y="{dyc + 4.8:.1f}" font-family="{sans}" font-size="13.8" font-weight="700" fill="{tcol}">'
            f'{title}<tspan dx="5" font-weight="400" font-size="13.2" fill="#475569">{sym_s}</tspan></text>'
        )
        label_svgs.append(
            f'<text x="684" y="{dyc + 4.8:.1f}" text-anchor="end" font-family="{sans}" font-size="13.2" fill="#334155">{stat_s}</text>'
        )
    ribbons_block = "\n    ".join(ribbon_svgs)
    labels_block = "\n    ".join(label_svgs)

    # --- Right panel (x in [718, 978]): spacious full-height X-crossing plot ---
    px0, px1 = 736.0, 938.0
    py0, py1 = 128.0, 276.0  # tall 148 px plot area below clean 2-col header
    xs_e = [px0 + 22.0, (px0 + px1) / 2.0, px1 - 22.0]

    def map_y(val, vmin, vmax):
        return py1 - (0.14 + 0.72 * (val - vmin) / (vmax - vmin)) * (py1 - py0)

    ys_loss = [map_y(v, min(e_loss), max(e_loss)) for v in e_loss]
    ys_verr = [map_y(v, min(v_err), max(v_err)) for v in v_err]
    loss_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs_e, ys_loss))
    verr_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs_e, ys_verr))
    loss_dots = "\n    ".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.2" fill="#D55E00" stroke="#FFFFFF" stroke-width="1.6"/>'
        for x, y in zip(xs_e, ys_loss)
    )
    verr_dots = "\n    ".join(
        f'<rect x="{x - 4.8:.1f}" y="{y - 4.8:.1f}" width="9.6" height="9.6" rx="1.4" fill="#0072B2" stroke="#FFFFFF" stroke-width="1.6"/>'
        for x, y in zip(xs_e, ys_verr)
    )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 400" width="1000" height="400"
     role="img" aria-labelledby="ga-title ga-desc">
  <title id="ga-title">Decoupling energy balance, transfer consistency and response accuracy in MPM</title>
  <desc id="ga-desc">Minimalist three-part graphical abstract: real Taylor-bar impact profiles (APIC 2.70% vs PIC 19.95% error), five-channel Sankey energy attribution from K0, and elastic MPM time-step reversal showing energy loss rising 2.3x as velocity error halves.</desc>

  <defs>
    <linearGradient id="ga-apic-fill" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#CBE7F6"/>
      <stop offset="50%" stop-color="#EBF6FC"/>
      <stop offset="100%" stop-color="#B9DFEF"/>
    </linearGradient>
    <linearGradient id="ga-k0-fill" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#1E293B"/>
      <stop offset="100%" stop-color="#334155"/>
    </linearGradient>
    <marker id="ga-arr-v0" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">
      <polygon points="0 0, 8 3, 0 6" fill="#0072B2"/>
    </marker>
  </defs>

  <rect width="1000" height="400" fill="#FFFFFF"/>

  <!-- LEFT: Real Taylor-bar geometry silhouettes -->
  <g id="ga-left">
    <text x="24" y="42" font-family="{sans}" font-size="16.2" font-weight="700" fill="#0F172A">Taylor Impact<tspan dx="7" font-weight="400" font-size="13.5" fill="#64748B">190 m/s</tspan></text>

    <!-- Rigid wall -->
    <rect x="34" y="108" width="12" height="162" fill="#F1F5F9"/>
    {hatch_svg}
    <line x1="46" y1="106" x2="46" y2="272" stroke="#334155" stroke-width="2.2"/>

    <!-- Impact arrow -->
    <line x1="238" y1="92" x2="146" y2="92" stroke="#0072B2" stroke-width="2.2" marker-end="url(#ga-arr-v0)"/>
    <text x="192" y="82" text-anchor="middle" font-family="{sans}" font-size="13.2" font-weight="600" fill="#005A8D"><tspan font-family="{mathf}" font-style="italic">V</tspan><tspan font-size="9.6" dy="2.5">0</tspan></text>

    <!-- Initial cylinder -->
    <rect x="{wall_x:.1f}" y="{cy - init_r:.1f}" width="{init_w:.1f}" height="{2 * init_r:.1f}"
          fill="#F8FAFC" fill-opacity="0.55" stroke="#94A3B8" stroke-width="1.2" stroke-dasharray="5,3.2"/>

    <!-- Centerline -->
    <line x1="42" y1="{cy:.1f}" x2="284" y2="{cy:.1f}" stroke="#CBD5E1" stroke-width="0.95" stroke-dasharray="8,3,2,3"/>

    <!-- APIC real profile -->
    <path d="{apic_path}" fill="url(#ga-apic-fill)" stroke="#0072B2" stroke-width="2.2" stroke-linejoin="round"/>
    <text x="118" y="{cy + 5:.1f}" text-anchor="middle" font-family="{sans}" font-size="14.2" font-weight="700" fill="#005A8D">APIC</text>

    <!-- PIC real profile -->
    <path d="{pic_path}" fill="#D55E00" fill-opacity="0.06" stroke="#D55E00" stroke-width="2.2" stroke-dasharray="6,3.2" stroke-linejoin="round"/>
    <text x="211" y="{cy + 5:.1f}" text-anchor="middle" font-family="{sans}" font-size="13.4" font-weight="700" fill="#C2410C">PIC</text>

    <!-- Experiment length tick + D/W markers -->
    <line x1="{exp_L_x:.1f}" y1="{cy - init_r - 14:.1f}" x2="{exp_L_x:.1f}" y2="{cy + init_r + 14:.1f}"
          stroke="#1E293B" stroke-width="1.2" stroke-dasharray="2.8,2.8"/>
    <polygon points="{wall_x + 2:.1f},{cy - exp_D_r - 5.5:.1f} {wall_x - 3.5:.1f},{cy - exp_D_r + 3.5:.1f} {wall_x + 7.5:.1f},{cy - exp_D_r + 3.5:.1f}"
             fill="#FFFFFF" stroke="#0F172A" stroke-width="1.5"/>
    <polygon points="{wall_x + 2:.1f},{cy + exp_D_r + 5.5:.1f} {wall_x - 3.5:.1f},{cy + exp_D_r - 3.5:.1f} {wall_x + 7.5:.1f},{cy + exp_D_r - 3.5:.1f}"
             fill="#FFFFFF" stroke="#0F172A" stroke-width="1.5"/>
    <polygon points="{exp_W_x:.1f},{cy - exp_W_r - 5:.1f} {exp_W_x + 5:.1f},{cy - exp_W_r:.1f} {exp_W_x:.1f},{cy - exp_W_r + 5:.1f} {exp_W_x - 5:.1f},{cy - exp_W_r:.1f}"
             fill="#FFFFFF" stroke="#0F172A" stroke-width="1.5"/>
    <polygon points="{exp_W_x:.1f},{cy + exp_W_r - 5:.1f} {exp_W_x + 5:.1f},{cy + exp_W_r:.1f} {exp_W_x:.1f},{cy + exp_W_r + 5:.1f} {exp_W_x - 5:.1f},{cy + exp_W_r:.1f}"
             fill="#FFFFFF" stroke="#0F172A" stroke-width="1.5"/>

    <!-- Minimal 2-row outcome strip -->
    <rect x="30" y="306" width="18" height="10" rx="1.8" fill="url(#ga-apic-fill)" stroke="#0072B2" stroke-width="1.5"/>
    <text x="56" y="316" font-family="{sans}" font-size="14.0" font-weight="700" fill="#007554">APIC: 2.70% error</text>

    <line x1="30" y1="344" x2="48" y2="344" stroke="#D55E00" stroke-width="2.4" stroke-dasharray="5,2.4"/>
    <text x="56" y="349" font-family="{sans}" font-size="14.0" font-weight="700" fill="#C2410C">PIC: 19.95% error</text>

    <polygon points="228,306 233,311 228,316 223,311" fill="#FFFFFF" stroke="#0F172A" stroke-width="1.4"/>
    <text x="240" y="316" font-family="{sans}" font-size="13.2" fill="#475569">Exp.</text>
  </g>

  <line x1="302" y1="28" x2="302" y2="372" stroke="#E2E8F0" stroke-width="1.1"/>

  <!-- CENTER: Open Sankey ribbon anatomy (zero card boxes, 1-line labels) -->
  <g id="ga-center">
    <text x="320" y="42" font-family="{sans}" font-size="16.2" font-weight="700" fill="#0F172A">Energy Attribution</text>

    <!-- Initial energy trunk -->
    <rect x="322" y="124" width="38" height="126" rx="4.5" fill="url(#ga-k0-fill)"/>
    <text x="341" y="193" text-anchor="middle" font-family="{mathf}" font-size="18.5" font-weight="700" fill="#FFFFFF"><tspan font-style="italic">K</tspan><tspan font-size="11.5" dy="3.2">0</tspan></text>

    <!-- Smooth ribbons + 1-line metrics -->
    {ribbons_block}
    {labels_block}

    <!-- Single crisp conservation equation -->
    <line x1="322" y1="332" x2="684" y2="332" stroke="#E2E8F0" stroke-width="1.0"/>
    <text x="503" y="362" text-anchor="middle" font-family="{mathf}" font-size="15.0" fill="#0F172A"><tspan font-style="italic">K</tspan><tspan dx="2.6">+</tspan><tspan dx="2.6" font-style="italic">K</tspan><tspan font-style="italic" font-size="10.2" dy="2.8">a</tspan><tspan dy="-2.8" dx="2.6">+</tspan><tspan dx="2.6" font-style="italic">U</tspan><tspan dx="2.6">+</tspan><tspan dx="2.6" font-style="italic" fill="#007554">W</tspan><tspan font-style="italic" font-size="10.2" dy="2.8" fill="#007554">p</tspan><tspan dy="-2.8" dx="2.6">+</tspan><tspan dx="2.6" font-style="italic" fill="#C2410C">D</tspan><tspan font-size="10.0" dy="2.8" fill="#C2410C">tr</tspan><tspan dy="-2.8" dx="2.6">+</tspan><tspan dx="2.6" font-style="italic" fill="#005A8D">L</tspan><tspan font-size="10.0" dy="2.8" fill="#005A8D">proj</tspan><tspan dy="-2.8" dx="3.4">=</tspan><tspan dx="3.4" font-style="italic">K</tspan><tspan font-size="10.0" dy="2.8">0</tspan><tspan dy="-2.8" dx="2.6">+</tspan><tspan dx="2.6" font-style="italic" fill="#8F3D6E">R</tspan><tspan font-style="italic" font-size="10.0" dy="2.8" fill="#8F3D6E">WU</tspan></text>
  </g>

  <line x1="704" y1="28" x2="704" y2="372" stroke="#E2E8F0" stroke-width="1.1"/>

  <!-- RIGHT: Spacious elastic MPM time-step reversal (X-crossing) -->
  <g id="ga-right">
    <text x="722" y="42" font-family="{sans}" font-size="16.2" font-weight="700" fill="#0F172A">Time-Step Reversal</text>
    <text x="722" y="64" font-family="{sans}" font-size="12.8" fill="#64748B">Elastic MPM wave (fixed grid)</text>

    <!-- Two-column header above plot (guaranteed zero overlap) -->
    <rect x="724" y="84" width="9" height="9" rx="1.5" fill="#0072B2"/>
    <text x="738" y="93" font-family="{sans}" font-size="13.2" font-weight="700" fill="#005A8D">Velocity error</text>
    <text x="738" y="111" font-family="{sans}" font-size="13.2" font-weight="700" fill="#005A8D">0.49&#x00D7; &#x2193;</text>

    <circle cx="888" cy="88.5" r="4.8" fill="#D55E00"/>
    <text x="898" y="93" font-family="{sans}" font-size="13.2" font-weight="700" fill="#C2410C">Energy loss</text>
    <text x="898" y="111" font-family="{sans}" font-size="13.2" font-weight="700" fill="#C2410C">2.3&#x00D7; &#x2191;</text>

    <!-- Open axes -->
    <line x1="{px0:.1f}" y1="{py0:.1f}" x2="{px0:.1f}" y2="{py1:.1f}" stroke="#94A3B8" stroke-width="1.2"/>
    <line x1="{px0:.1f}" y1="{py1:.1f}" x2="{px1:.1f}" y2="{py1:.1f}" stroke="#94A3B8" stroke-width="1.2"/>
    <line x1="{px1:.1f}" y1="{py0:.1f}" x2="{px1:.1f}" y2="{py1:.1f}" stroke="#CBD5E1" stroke-width="1.0" stroke-dasharray="3,3"/>

    <!-- Bold X-crossing curves -->
    <polyline points="{loss_poly}" fill="none" stroke="#D55E00" stroke-width="3.0"/>
    <polyline points="{verr_poly}" fill="none" stroke="#0072B2" stroke-width="3.0"/>
    {loss_dots}
    {verr_dots}

    <!-- Minimal endpoint values (clear of both curves) -->
    <text x="{xs_e[0] - 2:.1f}" y="{ys_loss[0] - 18:.1f}" text-anchor="start" font-family="{sans}" font-size="12.0" font-weight="600" fill="#C2410C">0.12%</text>
    <text x="{px1 + 7:.1f}" y="{ys_loss[2] + 4.5:.1f}" text-anchor="start" font-family="{sans}" font-size="12.2" font-weight="700" fill="#C2410C">0.27%</text>

    <!-- X ticks -->
    <text x="{xs_e[0]:.1f}" y="{py1 + 20:.1f}" text-anchor="middle" font-family="{sans}" font-size="12.4" fill="#475569">1/256</text>
    <text x="{xs_e[1]:.1f}" y="{py1 + 20:.1f}" text-anchor="middle" font-family="{sans}" font-size="12.4" fill="#475569">1/512</text>
    <text x="{xs_e[2]:.1f}" y="{py1 + 20:.1f}" text-anchor="middle" font-family="{sans}" font-size="12.4" fill="#475569">1/1024</text>
    <text x="{(px0 + px1) / 2:.1f}" y="{py1 + 40:.1f}" text-anchor="middle" font-family="{sans}" font-size="12.4" fill="#64748B"><tspan font-family="{mathf}" font-style="italic">&#x0394;t</tspan><tspan dx="4">refined &#x2192;</tspan></text>

    <!-- Crisp bottom takeaway -->
    <line x1="722" y1="332" x2="976" y2="332" stroke="#E2E8F0" stroke-width="1.0"/>
    <text x="849" y="362" text-anchor="middle" font-family="{sans}" font-size="13.8" font-weight="700" fill="#0F172A">Low energy loss &#x2260; high accuracy</text>
  </g>
</svg>
'''
    from PIL import Image

    fig_dir = PAPER / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    svg_path = fig_dir / "graphical_abstract.svg"
    pdf_path = fig_dir / "graphical_abstract.pdf"
    png_path = PAPER / "latex" / "build" / "graphical_abstract.png"
    tif_path = PAPER / "latex" / "build" / "graphical_abstract.tif"
    svg_path.write_text(svg, encoding="utf-8")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_w_px = 180.0 / 25.4 * 96.0
    subprocess.run(["rsvg-convert", "-f", "pdf", "-w", f"{pdf_w_px:.3f}", "-o", str(pdf_path), str(svg_path)], check=True)
    subprocess.run(["rsvg-convert", "-f", "png", "-w", "2500", "-o", str(png_path), str(svg_path)], check=True)
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        rgb.save(png_path, format="PNG", dpi=(300, 300))
        rgb.save(tif_path, format="TIFF", compression="tiff_lzw", dpi=(300, 300))
    print(f"wrote graphical_abstract (native SVG -> {pdf_path.name}, {png_path.name} & {tif_path.name} 2500x1000 @300dpi)", flush=True)
