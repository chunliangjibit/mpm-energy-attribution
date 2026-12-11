"""Independent 1D periodic affine-transfer experiment; no production imports.

From the research root:
  ./scripts/run_swarm.sh python papers/paper1_numerical_method/run_transfer_audit.py --run-id r1
Results are confined to this paper's experiments/transfer_audit/<run-id>.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["OMP_DYNAMIC"] = os.environ["MKL_DYNAMIC"] = "FALSE"

import numpy as np

PAPER = Path(__file__).resolve().parent
CONFIG = dict(length=1.0, total_mass=1.0, particles_per_cell=2,
              resolutions=[16, 32, 64], phases=[0.137, 0.381, 0.733],
              start_time=0.125, end_time=0.375,
              dt_values=[1/128, 1/256, 1/512], center_n=32, center_phase=0.381,
              contract_relative_tolerance=1e-10, velocity_rotation_rad=0.025,
              null_affine_relative_rms=0.2, velocity_scale=1.0,
              mean_velocity=1.0, amplitudes=[0.1, 0.025],
              branch_names=["intact", "affine_reset", "velocity_rotation", "affine_null", "declared_pic"],
              dtype="float64", N=1, T=1, seed=None)

# Independent, nondimensional elastic benchmark. No production imports.
ELASTIC_CONFIG = dict(length=1.0, rho=1.0, modulus=1.0, area=1.0,
    amplitude=0.01, phase=0.381, particles_per_cell=2, endpoint=1.0,
    cases=[[32, 512], [64, 256], [64, 512], [64, 1024], [128, 512]],
    workers=2, threads=1, memory_budget_MiB=512,
    potential="W(F)=E*(F-1)^2/2 per reference volume",
    update="quadratic APIC; old-stress grid kick; new-grid-velocity drift and F update",
    reference="x=X+A*sin(2*pi*X)*sin(2*pi*t); v=2*pi*A*sin(2*pi*X)*cos(2*pi*t)")


def elastic_reference(X, t):
    amplitude = ELASTIC_CONFIG["amplitude"]
    wave = 2*np.pi
    x = X + amplitude*np.sin(wave*X)*np.sin(wave*t)
    v = amplitude*wave*np.sin(wave*X)*np.cos(wave*t)
    F = 1 + amplitude*wave*np.cos(wave*X)*np.sin(wave*t)
    C = amplitude*wave**2*np.cos(wave*X)*np.cos(wave*t)/F
    return x, v, C, F


def elastic_step(state, m, V0, n, dt):
    """USL elastic APIC step, plus independently evaluated stage energies."""
    x, v, C, F = state
    y, mg, idx, w, d = scatter(x, v, C, m, n)
    s = x*n-np.floor(x*n-0.5)
    # Derivatives of shape functions with respect to the evaluation coordinate x.
    dw = n*np.column_stack((s-1.5, -2*(s-1), s-0.5))
    P = ELASTIC_CONFIG["modulus"]*(F-1)
    force = -np.bincount(idx.ravel(), weights=(V0[:, None]*P[:, None]*F[:, None]*dw).ravel(), minlength=n)
    advanced = y+dt*force/mg
    vnew = np.sum(w*advanced[idx], axis=1)
    D = 0.25/n**2
    Cnew = np.sum(w*advanced[idx]*d, axis=1)/D
    Fnew = (1+dt*np.sum(dw*advanced[idx], axis=1))*F
    xnew = x+dt*vnew
    K0, K1 = kinetic(v, m), kinetic(vnew, m)
    U0 = 0.5*float(np.dot(V0, ELASTIC_CONFIG["modulus"]*(F-1)**2))
    U1 = 0.5*float(np.dot(V0, ELASTIC_CONFIG["modulus"]*(Fnew-1)**2))
    A0, A1 = D*kinetic(C, m), D*kinetic(Cnew, m)
    Ls = 0.5*float(np.sum(m[:, None]*w*(v[:, None]+C[:, None]*d-y[idx])**2))
    Lf = 0.5*float(np.sum(m[:, None]*w*(advanced[idx]-vnew[:, None]-Cnew[:, None]*d)**2))
    work = dt*float(np.dot(0.5*(y+advanced), force))
    delta_E = K1+U1-K0-U0
    balance = -Ls-Lf-(A1-A0)+work+U1-U0
    row = dict(scatter_loss=Ls, fit_loss=Lf, delta_auxiliary=A1-A0,
        grid_work=work, delta_elastic=U1-U0, force_storage_residual=work+U1-U0,
        delta_physical=delta_E, balance_residual=delta_E-balance,
        scatter_identity_residual=kinetic(y,mg)-K0-A0+Ls,
        fit_identity_residual=kinetic(advanced,mg)-K1-A1-Lf,
        kick_identity_residual=kinetic(advanced,mg)-kinetic(y,mg)-work,
        net_force=float(np.sum(force)), min_F=float(Fnew.min()),
        max_partition_error=float(np.max(abs(w.sum(axis=1)-1))),
        max_first_moment_error=float(np.max(abs(np.sum(w*d,axis=1)))),
        max_second_moment_error=float(np.max(abs(np.sum(w*d*d,axis=1)-D))))
    return (xnew, vnew, Cnew, Fnew), row


def elastic_checks():
    """Patch, all-node assembly and virtual-work checks independent of the run."""
    n=32
    X=(np.arange(2*n)+ELASTIC_CONFIG["phase"])/(2*n)
    m=np.full(len(X),1/len(X)); V0=m.copy()
    state=elastic_reference(X, 0.173)
    x,v,C,F=state
    grid,mg,idx,w,d=scatter(x,v,C,m,n)
    independent,independent_mass,_=full_node_assembly(x,v,C,m,n)
    p2g_error=float(max(np.max(abs(grid-independent)), np.max(abs(mg-independent_mass))))
    # Full periodic basis evaluated separately; finite differences verify its gradient.
    def basis(xx):
        delta=(np.arange(n)[None,:]/n-xx[:,None]+.5)%1-.5
        q=abs(delta*n)
        return np.where(q<.5,.75-q*q,np.where(q<1.5,.5*(1.5-q)**2,0))
    eps=1e-7
    derivative=(basis(x+eps)-basis(x-eps))/(2*eps)
    s=x*n-np.floor(x*n-.5)
    dw=n*np.column_stack((s-1.5,-2*(s-1),s-.5))
    full_dw=np.zeros((len(X),n)); np.put_along_axis(full_dw,idx,dw,axis=1)
    derivative_error=float(np.max(abs(derivative-full_dw)))
    P=F-1
    force=-np.sum((V0*P*F)[:,None]*full_dw,axis=0)
    direction=np.sin(4*np.pi*np.arange(n)/n)
    variation=F*(full_dw@direction)
    energies=[.5*np.dot(V0,(F+sign*eps*variation-1)**2) for sign in (1,-1)]
    work_error=abs((energies[0]-energies[1])/(2*eps)+np.dot(force,direction))
    # Rigid translation evolves through changing stencils with no stress or C.
    rigid=(X.copy(),np.full(len(X),.1),np.zeros(len(X)),np.ones(len(X)))
    for _ in range(128):
        rigid,_=elastic_step(rigid,m,V0,n,1/512)
    rigid_error=float(max(np.max(abs(rigid[0]-X-.025)),np.max(abs(rigid[1]-.1)),np.max(abs(rigid[3]-1))))
    exact_energy=[]
    for t in [0,.125,.25,.5,1]:
        _,vr,_,Fr=elastic_reference(X,t)
        exact_energy.append(kinetic(vr,m)+.5*np.dot(V0,(Fr-1)**2))
    exact_energy_error=float(max(abs(np.asarray(exact_energy)-(np.pi*.01)**2)))
    assert p2g_error<1e-13 and derivative_error<2e-7 and work_error<1e-10
    assert rigid_error<1e-12 and exact_energy_error<1e-16
    return dict(all_node_p2g_error=p2g_error, basis_derivative_error=derivative_error,
        virtual_work_error=work_error, rigid_translation_error=rigid_error,
        exact_reference_energy_error=exact_energy_error)


def elastic_case(job):
    n,steps,root=job
    out=Path(root)/f"n{n}_steps{steps}";out.mkdir()
    started=time.perf_counter();dt=1/steps
    write_json(out/"config.json",dict(ELASTIC_CONFIG,n=n,steps=steps,dt=dt))
    write_json(out/"execution_start.json",dict(pid=os.getpid(),N=2,T=1))
    rows=[];states=[];exit_code=1
    try:
        X=(np.arange(2*n)+ELASTIC_CONFIG["phase"])/(2*n)
        m=np.full(len(X),1/len(X));V0=m.copy()
        state=elastic_reference(X,0)
        E0=kinetic(state[1],m)
        cumulative={k:0.0 for k in ["scatter_loss","fit_loss","delta_auxiliary","grid_work","delta_elastic","force_storage_residual","delta_physical"]}
        last={k:0.0 for k in cumulative}
        residual_max=0.0
        for step in range(steps+1):
            t=step*dt;x,v,C,F=state;xr,vr,Cr,Fr=elastic_reference(X,t)
            K=kinetic(v,m);U=.5*float(np.dot(V0,(F-1)**2));Ka=kinetic(C,m)*.25/n**2
            row=dict(step=step,time=t,kinetic=K,elastic=U,physical=K+U,auxiliary=Ka,
                physical_relative_change=(K+U-E0)/E0,momentum=float(np.dot(m,v)),
                position_rms=rms(x-xr,m),velocity_rms=rms(v-vr,m),F_rms=rms(F-Fr,m),min_F=float(min(F)))
            row.update({"step_"+k:value for k,value in last.items()})
            row.update({"cumulative_"+k:value for k,value in cumulative.items()})
            row["cumulative_identity_residual"]=(K+U-E0)-(-cumulative["scatter_loss"]-cumulative["fit_loss"]-cumulative["delta_auxiliary"]+cumulative["force_storage_residual"])
            rows.append(row);states.append(np.stack(state))
            if step==steps:break
            state,last=elastic_step(state,m,V0,n,dt)
            assert last["min_F"]>0
            for k in cumulative:cumulative[k]+=last[k]
            residual_max=max(residual_max,abs(last["balance_residual"]),abs(last["scatter_identity_residual"]),abs(last["fit_identity_residual"]),abs(last["kick_identity_residual"]))
            assert residual_max<1e-15
            assert max(abs(last[k]) for k in ["max_partition_error","max_first_moment_error","max_second_moment_error"])<1e-12
        # Consistent columns at t=0, before any stage quantities exist.
        fieldnames=list(rows[-1]); rows=[{k:r.get(k,0.0) for k in fieldnames} for r in rows]
        write_csv(out/"history.csv",rows)
        np.savez_compressed(out/"state.snapshot.npz",X=X,m=m,V0=V0,states=np.asarray(states),times=np.arange(steps+1)*dt)
        def time_norm(key):
            return float(np.sqrt(np.trapezoid(np.array([r[key] for r in rows])**2,dx=dt)))
        result=dict(n=n,steps=steps,dt=dt,cfl=dt*n,
            velocity_L2_time=time_norm("velocity_rms"),position_L2_time=time_norm("position_rms"),
            max_velocity_rms=max(r["velocity_rms"] for r in rows),
            max_physical_relative_change=max(abs(r["physical_relative_change"]) for r in rows),
            final_physical_relative_change=rows[-1]["physical_relative_change"],
            max_identity_residual=max(abs(r["cumulative_identity_residual"]) for r in rows),
            max_stage_identity_residual=residual_max,max_momentum=max(abs(r["momentum"]) for r in rows),
            min_F=min(r["min_F"] for r in rows),initial_energy=E0,
            cumulative=cumulative,termination="completed_fixed_endpoint",classification="independent_elastic_mpm_benchmark")
        write_json(out/"summary.json",result);exit_code=0
        return result
    except Exception as exc:
        if rows:write_json(out/"partial_history.json",rows)
        write_json(out/"summary.json",dict(termination="exception",error=repr(exc)))
        raise
    finally:
        write_json(out/"execution.json",dict(exit_code=exit_code,pid=os.getpid(),N=2,T=1,
            wall_seconds=time.perf_counter()-started,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def elastic_main(run_id):
    out=PAPER/"experiments/elastic_transfer"/run_id;out.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter();exit_code=1
    (out/"source_runner.py").write_bytes(Path(__file__).read_bytes())
    (out/"protocol_at_run.md").write_bytes((PAPER/"28_elastic_mpm_verification.md").read_bytes())
    write_json(out/"config.json",ELASTIC_CONFIG)
    (out/"command.txt").write_text("./scripts/run_swarm.sh python papers/paper1_numerical_method/run_transfer_audit.py --experiment elastic --run-id "+run_id+"\n")
    write_json(out/"environment.json",dict(executable=sys.executable,python=sys.version,numpy=np.__version__,
        platform=platform.platform(),N=2,T=1,memory_budget_MiB=512,
        thread_environment={k:os.environ[k] for k in os.environ if k.endswith("NUM_THREADS") or k.endswith("DYNAMIC")}))
    try:
        checks=elastic_checks();write_json(out/"local_checks.json",checks)
        with ProcessPoolExecutor(max_workers=2) as pool:
            results=list(pool.map(elastic_case,[(n,steps,str(out)) for n,steps in ELASTIC_CONFIG["cases"]]))
        write_json(out/"summary.json",dict(termination="completed_all_five_cases",checks=checks,cases=results))
        write_csv(out/"history.csv",[{k:v for k,v in result.items() if k!="cumulative"} for result in results])
        exit_code=0;print(json.dumps(dict(output=str(out),cases=results)))
    except Exception as exc:
        write_json(out/"summary.json",dict(termination="exception",error=repr(exc)));raise
    finally:
        write_json(out/"execution.json",dict(exit_code=exit_code,wall_seconds=time.perf_counter()-started,N=2,T=1,
            finished_at_utc=datetime.now(timezone.utc).isoformat()))
        write_json(out/"manifest.json",{str(f.relative_to(out)):sha(f.read_bytes()) for f in sorted(out.rglob("*")) if f.is_file() and f.name!="manifest.json"})


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reference(X, t):
    a, b = CONFIG["amplitudes"]
    v = CONFIG["mean_velocity"] + a*np.sin(2*np.pi*X) + b*np.cos(6*np.pi*X)
    derivative = 2*np.pi*a*np.cos(2*np.pi*X) - 6*np.pi*b*np.sin(6*np.pi*X)
    jacobian = 1 + t*derivative
    assert np.min(jacobian) > 0
    return X + t*v, v, derivative/jacobian


def initial(n, phase):
    count = CONFIG["particles_per_cell"]*n
    X = (np.arange(count, dtype=float) + phase)/count
    m = np.full(count, CONFIG["total_mass"]/count)
    return X, m, reference(X, CONFIG["start_time"])


def local_stencil(x, n):
    xp = x*n
    base = np.floor(xp - 0.5).astype(int)
    s = xp-base
    w = np.column_stack((0.5*(1.5-s)**2, 0.75-(s-1)**2, 0.5*(s-0.5)**2))
    unwrapped = base[:, None] + np.arange(3)
    d = unwrapped/n - x[:, None]
    return unwrapped % n, w, d


def scatter(x, v, C, m, n):
    idx, w, d = local_stencil(x, n)
    mg = np.bincount(idx.ravel(), weights=(m[:, None]*w).ravel(), minlength=n)
    momentum = np.bincount(idx.ravel(), weights=(m[:, None]*w*(v[:, None]+C[:, None]*d)).ravel(), minlength=n)
    assert np.min(mg) > 0
    return momentum/mg, mg, idx, w, d


def full_node_assembly(x, v, C, m, n):
    # Independent all-node distances and piecewise basis evaluation.
    nodes = np.arange(n)/n
    d = (nodes[None, :]-x[:, None]+0.5) % 1.0 - 0.5
    q = np.abs(d*n)
    weights = np.where(q < 0.5, 0.75-q*q,
                       np.where(q < 1.5, 0.5*(1.5-q)**2, 0.0))
    masses = np.sum(m[:, None]*weights, axis=0)
    affine_map = (m[:, None]*weights*d).T/masses[:, None]
    grid = np.sum(m[:, None]*weights*(v[:, None]+C[:, None]*d), axis=0)/masses
    return grid, masses, affine_map


def rms(a, m):
    return float(np.sqrt(np.dot(m, a*a)/np.sum(m)))


def kinetic(v, m):
    return float(0.5*np.dot(m, v*v))


def variants(X, m, state, n):
    x, v, C = state
    mean = np.dot(m, v)/np.sum(m)
    deviation = v-mean
    other = np.cos(4*np.pi*X)
    other -= np.dot(m, other)/np.sum(m)
    other -= np.dot(m, other*deviation)/np.dot(m, deviation*deviation)*deviation
    other *= rms(deviation, m)/rms(other, m)
    angle = CONFIG["velocity_rotation_rad"]
    rotated = mean+np.cos(angle)*deviation+np.sin(angle)*other
    _, _, B = full_node_assembly(x, v, C, m, n)
    _, singular, Vh = np.linalg.svd(B, full_matrices=True)
    threshold = np.finfo(float).eps*max(B.shape)*singular[0]
    rank = int(np.count_nonzero(singular > threshold))
    null = Vh[rank:].T
    probe = np.cos(10*np.pi*X)
    delta = null@(null.T@probe)
    assert rms(delta, m) > 1e-12
    delta *= CONFIG["null_affine_relative_rms"]*rms(C, m)/rms(delta, m)
    states = dict(intact=(x.copy(), v.copy(), C.copy()),
                  affine_reset=(x.copy(), v.copy(), np.zeros_like(C)),
                  velocity_rotation=(x.copy(), rotated, C.copy()),
                  affine_null=(x.copy(), v.copy(), C+delta),
                  declared_pic=(x.copy(), v.copy(), np.zeros_like(C)))
    return states, rank


def acceptance_audit(n, phase, arrays):
    X, m, target = initial(n, phase)
    states, rank = variants(X, m, target, n)
    x0, v0, C0 = target
    rows = []
    for branch, (x, v, C) in states.items():
        intended_C = np.zeros_like(C0) if branch == "declared_pic" else C0
        declared, declared_mass, _ = full_node_assembly(x0, v0, intended_C, m, n)
        actual, mass, idx, w, d = scatter(x, v, C, m, n)
        assert np.max(np.abs(mass-declared_mass)) < 1e-13
        assert np.max(np.abs(w.sum(axis=1)-1)) < 1e-13
        assert np.max(np.abs(np.sum(w*d*d, axis=1)-0.25/n**2)) < 1e-13
        grid_delta = actual-declared
        next_delta = np.sum(w*grid_delta[idx], axis=1)
        feedback = rms(grid_delta, mass)
        next_difference = rms(next_delta, m)
        assert next_difference <= feedback+1e-12
        row = dict(n=n, phase=phase, branch=branch,
                   kinetic_relative_residual=abs(kinetic(v, m)-kinetic(v0, m))/kinetic(v0, m),
                   momentum_residual=abs(float(np.dot(m, v-v0))),
                   current_velocity_rms=rms(v-v0, m), current_position_rms=rms(x-x0, m),
                   scaled_affine_state_rms=rms((C-intended_C)/n, m),
                   feedback_mass_rms=feedback, next_gather_velocity_rms=next_difference,
                   gather_to_feedback_ratio=next_difference/feedback if feedback > 1e-12 else None,
                   affine_map_rank=rank, affine_null_dimension=len(C)-rank)
        tol = CONFIG["contract_relative_tolerance"]
        row["conventional_current_contract_pass"] = max(row[k] for k in (
            "kinetic_relative_residual", "momentum_residual", "current_velocity_rms", "current_position_rms")) <= tol
        row["feedback_contract_pass"] = feedback <= tol
        if branch in ("intact", "declared_pic"):
            assert row["conventional_current_contract_pass"] and row["feedback_contract_pass"]
        elif branch == "affine_reset":
            assert row["conventional_current_contract_pass"] and not row["feedback_contract_pass"]
        elif branch == "velocity_rotation":
            assert row["kinetic_relative_residual"] < tol and row["momentum_residual"] < tol
            assert row["current_velocity_rms"] > tol
        elif branch == "affine_null":
            assert row["conventional_current_contract_pass"] and row["feedback_contract_pass"]
            assert row["scaled_affine_state_rms"] > tol and next_difference < tol
        tag = f"n{n}_p{str(phase).replace('.', '_')}_{branch}"
        for key, value in dict(X=X, m=m, x=x, v=v, C=C, declared=declared, actual=actual).items():
            arrays[f"{tag}_{key}"] = value
        rows.append(row)
    return rows


def advance(state, m, n, dt, pic=False):
    x, v, C = state
    grid, _, idx, w, d = scatter(x, v, C, m, n)
    new_v = np.sum(w*grid[idx], axis=1)
    new_C = np.sum(w*grid[idx]*d, axis=1)/np.sum(w*d*d, axis=1)
    if pic:
        new_C.fill(0.0)
    return x+dt*new_v, new_v, new_C


def trajectory(n, dt, branch, out, arrays):
    started = time.perf_counter()
    phase = CONFIG["center_phase"]
    X, m, target = initial(n, phase)
    states, _ = variants(X, m, target, n)
    state = states[branch]
    start, end = CONFIG["start_time"], CONFIG["end_time"]
    steps = round((end-start)/dt)
    assert abs(start+steps*dt-end) < 1e-14
    vref = reference(X, start)[1]
    K0 = kinetic(vref, m)
    mean = float(np.dot(m, vref))
    fluct0 = kinetic(vref-mean, m)
    history, state_history = [], []
    for step in range(steps+1):
        t = start+step*dt
        xr, vr, Cr = reference(X, t)
        x, v, C = state
        state_history.append(np.stack((x, v, C)))
        K = kinetic(v, m)
        history.append(dict(step=step, time=t, position_rms=rms(x-xr, m),
                            velocity_rms=rms(v-vr, m), affine_gradient_rms=rms(C-Cr, m),
                            kinetic=K, kinetic_relative_change=(K-K0)/K0,
                            fluctuation_energy=kinetic(v-mean, m),
                            fluctuation_relative_change=(kinetic(v-mean, m)-fluct0)/fluct0,
                            momentum=float(np.dot(m, v)),
                            affine_auxiliary=0.5*float(np.dot(m, C*C))*0.25/n**2))
        if step != steps:
            state = advance(state, m, n, dt, branch == "declared_pic")
    label = f"n{n}_steps{steps}_{branch}"
    write_csv(out/f"history_{label}.csv", history)
    for key, value in dict(X=X, m=m, initial_x=states[branch][0], initial_v=states[branch][1],
                           initial_C=states[branch][2], final_x=state[0], final_v=state[1], final_C=state[2]).items():
        arrays[f"{label}_{key}"] = value
    arrays[f"{label}_full_history"] = np.stack(state_history)
    return dict(case=label, n=n, phase=phase, dt=dt, steps=steps, branch=branch,
                end_time=end, max_position_rms=max(h["position_rms"] for h in history),
                max_velocity_rms=max(h["velocity_rms"] for h in history),
                max_abs_kinetic_relative_change=max(abs(h["kinetic_relative_change"]) for h in history),
                final_fluctuation_relative_change=history[-1]["fluctuation_relative_change"],
                momentum_peak=max(abs(h["momentum"]-mean) for h in history),
                mean_grid_cells_traversed=float(np.mean(np.abs(np.floor(state[0]*n)-np.floor(states[branch][0]*n)))),
                wall_seconds=time.perf_counter()-started, history_file=f"history_{label}.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--experiment", choices=("force_free", "elastic"), default="force_free")
    args = parser.parse_args()
    if not args.run_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError("run-id must be a simple alphanumeric identifier")
    if args.experiment == "elastic":
        return elastic_main(args.run_id)
    out = PAPER/"experiments"/"transfer_audit"/args.run_id
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    source = Path(__file__).read_bytes()
    protocol = (PAPER/"21_cpm_scope_and_independent_audit.md").read_bytes()
    (out/"source_runner.py").write_bytes(source)
    (out/"protocol_at_run.md").write_bytes(protocol)
    write_json(out/"config.json", CONFIG)
    write_json(out/"reference.json", dict(kind="analytic_force_free_material_trajectories",
        source="equations in protocol_at_run.md", scope="1D periodic, zero stress, no crossing",
        feedback_reference="independent all-node assembly from declared accepted state",
        continuum_error_reference="x=X+t*v0(X), v=v0(X); no reference injected during advance"))
    (out/"command.txt").write_text("./scripts/run_swarm.sh python papers/paper1_numerical_method/run_transfer_audit.py --run-id "+args.run_id+"\n")
    write_json(out/"environment.json", dict(python=sys.version, executable=sys.executable,
        numpy=np.__version__, platform=platform.platform(), N=1, T=1,
        thread_environment={k:os.environ[k] for k in os.environ if k.endswith("NUM_THREADS")},
        independent_of_production_solver=True))
    exit_code = 0
    try:
        arrays, acceptance, trajectories = {}, [], []
        for n in CONFIG["resolutions"]:
            for phase in CONFIG["phases"]:
                acceptance.extend(acceptance_audit(n, phase, arrays))
        write_csv(out/"acceptance_comparison.csv", acceptance)
        jobs = [(32, 1/256, branch) for branch in CONFIG["branch_names"]]
        jobs += [(n, 1/256, "intact") for n in (16, 64)]
        jobs += [(32, dt, "intact") for dt in (1/128, 1/512)]
        for n, dt, branch in jobs:
            trajectories.append(trajectory(n, dt, branch, out, arrays))
        write_csv(out/"trajectory_comparison.csv", trajectories)
        np.savez_compressed(out/"state.snapshot.npz", **arrays)
        summary = dict(classification="independent_controlled_sensitivity",
            termination="completed_prespecified_endpoints", acceptance_cases=len(acceptance),
            trajectory_cases=len(trajectories), runtime_seconds=time.perf_counter()-start,
            max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            source_sha256=sha(source), protocol_sha256=sha(protocol),
            state_sha256=sha((out/"state.snapshot.npz").read_bytes()),
            diagnostic_definition="mass norms; velocity scale 1; fixed support gather bound",
            scope=["not production MPM", "no elastic force/contact", "prespecified constructed interventions, not blinded detection",
                   "no independent team replication", "no full-cycle elastic transferability conclusion"],
            acceptance=acceptance, trajectories=trajectories)
        write_json(out/"summary.json", summary)
        print(json.dumps(dict(output=str(out), cases=len(acceptance), trajectories=trajectories), ensure_ascii=False))
    except Exception as exc:
        exit_code = 1
        write_json(out/"summary.json", dict(classification="failed_execution", termination="exception",
            exception=repr(exc), source_sha256=sha(source), protocol_sha256=sha(protocol)))
        raise
    finally:
        write_json(out/"execution.json", dict(exit_code=exit_code,
            finished_at_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-start,
            command_file="command.txt", N=1, T=1))
        write_json(out/"manifest.json", {f.name:sha(f.read_bytes()) for f in sorted(out.iterdir()) if f.is_file() and f.name != "manifest.json"})


if __name__ == "__main__":
    main()
