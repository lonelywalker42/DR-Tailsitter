"""中文说明：样条自由坐标→局部隐函数逆→路径/储备约束的链式组装。

求根保持连续分支。求解器域外试探点可使用舵效的局部线性延长构造残差，
显式表域行排除这些点；正式物理重建/独立审计从不外推舵效表。
"""
from __future__ import annotations
import math
import numpy as np
from dr_tailsitter.aircraft.implicit import FIELDS
from dr_tailsitter.capability.maneuver import query_anchor
from dr_tailsitter.capability.reserve_profile import physical_demand_scale
from dr_tailsitter.reference.flat_spline import endpoint_elimination, _variable_coefficient_bound_mask, VELOCITY_FREE_SCALE, GAMMA_FREE_SCALE

KEYS = ("V_mps", "gamma_rad", "nx", "nz", "jx", "jz", "kx", "kz", "ellx", "ellz")


def physical_rows(physics, values, query):
    """返回原物理条件的归一化 margin 和 10 个局部输入的 Jacobian。

额外两行约束原始舵效表域，确保试探点的数值延长不扩大可行集合。
"""
    margins, d = _physical_values_and_fields(physics, values, query)
    alpha, model_valid, signs = physical_jacobian_context(query, d)
    return margins, physical_jacobian_from_context(
        physics, values, alpha, model_valid, signs,
    )


def physical_jacobian_context(query, fields):
    """Keep only the inverse-result data needed by the deferred Jacobian."""
    result = query.result
    if result is None:
        return (np.nan, False, (np.nan, np.nan, np.nan))
    signs = (
        float(fields.get("thrust_dot_Nps", np.nan)),
        float(fields.get("delta_edot_radps", np.nan)),
        float(fields.get("q_radps", np.nan)),
    )
    return (float(result.alpha_rad), bool(query.model_valid), signs)


def physical_jacobian_from_context(physics, values, alpha, model_valid, fields):
    """Build the local physical Jacobian from compact cached inverse data."""
    if not model_valid or not math.isfinite(alpha):
        return np.zeros((len(physics.constraint_names()) + 2, 10))
    jac = np.asarray(physics.implicit_kernel().derivative(np.r_[alpha, values]))
    J = dict(zip(FIELDS, jac))
    cfg = physics.config
    ts = max(1, abs(cfg.thrust_max_N))
    ds = max(1, abs(math.radians(cfg.elevator_max_deg)))
    zero = np.zeros(10)
    rows = [
        J["thrust_N"] / ts,
        -J["thrust_N"] / ts,
        J["delta_e_rad"] / ds,
        -J["delta_e_rad"] / ds,
        J["thrust_command_N"] / ts,
        -J["thrust_command_N"] / ts,
        J["delta_command_rad"] / ds,
        -J["delta_command_rad"] / ds,
        zero,
    ]
    if cfg.thrust_rate_limit_Nps is not None:
        rows.append(-np.sign(fields[0]) * J["thrust_dot_Nps"] / cfg.thrust_rate_limit_Nps)
    if cfg.elevator_rate_limit_degps is not None:
        rate = math.radians(cfg.elevator_rate_limit_degps)
        rows.append(-np.sign(fields[1]) * J["delta_edot_radps"] / rate)
    if cfg.q_limit_radps is not None:
        rows.append(-np.sign(fields[2]) * J["q_radps"])
    # 原表域以 delta 等价约束；表内 piecewise-linear 反解回代残差恒为零。
    rows.extend([J["delta_e_rad"], -J["delta_e_rad"]])
    local = np.vstack(rows)
    bad = ~np.all(np.isfinite(local), axis=1)
    local[bad] = 0
    return local


def _physical_values_and_fields(physics, values, query):
    """Return margins and kernel outputs, retaining the original invalid-allocation extension."""
    nc = len(physics.constraint_names()) + 2
    result = query.result
    if result is None or not query.model_valid or not math.isfinite(result.alpha_rad):
        return np.full(nc, -1e6), {}
    d = {name: float(getattr(result, name)) for name in FIELDS}
    # The inverse adapter sets allocated elevator outputs to NaN outside the
    # DCM range. The NLP historically evaluated the local table extension at
    # those trial points and enforced its explicit table-domain rows. Keep
    # that behavior while avoiding a duplicate kernel value evaluation on the
    # common in-domain path.
    if not all(math.isfinite(d[name]) for name in ("delta_e_rad", "delta_edot_radps", "delta_command_rad")):
        output, _F, _Fg, _target, _B = physics.implicit_kernel().values(result.alpha_rad, values)
        d = dict(zip(FIELDS, map(float, output)))
    cfg = physics.config
    aero = physics.aero
    ts = max(1, abs(cfg.thrust_max_N))
    ds = max(1, abs(math.radians(cfg.elevator_max_deg)))
    margins = [
        (d["thrust_N"] - cfg.thrust_min_N) / ts,
        (cfg.thrust_max_N - d["thrust_N"]) / ts,
        (d["delta_e_rad"] - math.radians(cfg.elevator_min_deg)) / ds,
        (math.radians(cfg.elevator_max_deg) - d["delta_e_rad"]) / ds,
        (d["thrust_command_N"] - cfg.thrust_min_N) / ts,
        (cfg.thrust_max_N - d["thrust_command_N"]) / ts,
        (d["delta_command_rad"] - math.radians(cfg.elevator_min_deg)) / ds,
        (math.radians(cfg.elevator_max_deg) - d["delta_command_rad"]) / ds,
        1.0,
    ]
    if cfg.thrust_rate_limit_Nps is not None:
        margins.append(1 - abs(d["thrust_dot_Nps"]) / cfg.thrust_rate_limit_Nps)
    if cfg.elevator_rate_limit_degps is not None:
        rate = math.radians(cfg.elevator_rate_limit_degps)
        margins.append(1 - abs(d["delta_edot_radps"]) / rate)
    if cfg.q_limit_radps is not None:
        margins.append(cfg.q_limit_radps - abs(d["q_radps"]))
    # 原表域以 delta 等价约束；表内 piecewise-linear 反解回代残差恒为零。
    margins.extend([
        d["delta_e_rad"] - aero.elevator_rad[0],
        aero.elevator_rad[-1] - d["delta_e_rad"],
    ])
    output = np.asarray(margins, dtype=float)
    output[~np.isfinite(output)] = -1e6
    return output, d


def flat_constraints(problem, q, *, compute_jacobian=True):
    """组装约束值；需要时再计算真实自由坐标 Jacobian。"""
    path=problem._flat_trajectory(q); cfg=problem.config; physics=problem.physics; n=len(q)
    sample_cache={}
    def sample(phase):
        phase=float(phase)
        if phase not in sample_cache:
            sample_cache[phase]=path.sample_jacobian(phase)
        return sample_cache[phase]
    families=[];metadata=[];physical_entries={"complete_Xi":[],"reserve_witness":[]}
    def add(name, vals, jac, labels=None):
        vals=np.asarray(vals).reshape(-1)
        jacobian = None if jac is None else np.asarray(jac).reshape(-1,n)
        families.append((name,vals,jacobian))
        metadata.extend(labels if labels is not None else [{"family":name,"constraint_name":f"{name}_{i}",
            "s":None,"t_s":None,"normalization":"same normalized margin as NLP"} for i in range(len(vals))])
    names=(*physics.constraint_names(),"allocation_table_lower","allocation_table_upper")
    def labels(family,phase,point=None):
        return [{"family":family,"constraint_name":name,"s":float(phase),"t_s":float(phase*path.duration_s),
                 "normalization":"core inverse constraint scaling / table domain in rad",
                 "physical_query":"Xi0" if point is not None else "Xi",
                 "demand_point":None if point is None else np.asarray(point).tolist()} for name in names]
    _vp,_gp,null=endpoint_elimination(cfg.direction,interval_count=cfg.spline_intervals)
    cv=np.zeros((path.coefficient_count,n)); cg=cv.copy()
    cv[:,:path.free_per_curve]=null*VELOCITY_FREE_SCALE
    cg[:,path.free_per_curve:path.free_count]=null*GAMMA_FREE_SCALE
    mask=_variable_coefficient_bound_mask(cfg.spline_intervals)
    add("spline_coefficients",path.optimization_coefficient_inequalities(),np.vstack([cv,-cv,cg,-cg])[mask])
    physical_phases=np.unique(np.r_[np.linspace(0,1,cfg.mesh_points),np.linspace(0,1,cfg.dense_physical_grid_count or 65),problem.extra_path_times])
    vals=[]; jac=[]; anchor=None;ledger=[]
    for phase in physical_phases:
        s,S=sample(phase); x=np.asarray([s[k] for k in KEYS]); chain=np.vstack([S[k] for k in KEYS])
        query=physics.reference(x[0],x[1],x[2:4],x[4:6],x[6:8],x[8:10],branch_anchor=anchor)
        anchor=query_anchor(query,anchor)
        if compute_jacobian:
            m, J = physical_rows(physics, x, query)
            jac.extend(J @ chain)
        else:
            m, fields = _physical_values_and_fields(physics, x, query)
            context = physical_jacobian_context(query, fields)
            physical_entries["complete_Xi"].append((x, context, chain))
        vals.extend(m)
        ledger.extend(labels("complete_Xi",phase))
    add("complete_Xi",vals,jac if compute_jacobian else None,ledger)
    from dr_tailsitter.ocp.config import reserve_mode_witness_points, display_mode_label
    points=[p for p,_b,_k in reserve_mode_witness_points(cfg.mode,problem.demand,problem.W,
        boundary_count=cfg.exchange_boundary_count,include_interior=cfg.include_interior_witnesses,extra_points=problem.extra_points)]
    if points or problem.extra_witnesses:
        vals=[]; jac=[]; centers=[]; anchor=None;ledger=[]
        phases=np.linspace(0,1,cfg.mesh_points)
        for phase in phases:
            s,S=sample(phase); x=np.asarray([s[k] for k in KEYS]); x[4:]=0
            chain=np.vstack([S[k] for k in KEYS]); chain[4:]=0
            query=physics.constant(x[:2],x[2:4],branch_anchor=anchor); anchor=query_anchor(query,anchor)
            centers.append(anchor)
            radius=physical_demand_scale(problem.demand,cfg.demand_mu,cfg.reserve_radius_profile,float(phase))
            for point in points:
                xx=x.copy(); xx[2:4]+=radius*point
                query=physics.constant(xx[:2],xx[2:4],branch_anchor=anchor)
                if compute_jacobian:
                    m, J = physical_rows(physics, xx, query)
                    jac.extend(J @ chain)
                else:
                    m, fields = _physical_values_and_fields(physics, xx, query)
                    context = physical_jacobian_context(query, fields)
                    physical_entries["reserve_witness"].append((xx, context, chain))
                vals.extend(m)
                ledger.extend(labels("reserve_witness",phase,point))
        for phase,point in problem.extra_witnesses:
            s,S=sample(phase); x=np.asarray([s[k] for k in KEYS]); x[4:]=0
            chain=np.vstack([S[k] for k in KEYS]); chain[4:]=0
            radius=physical_demand_scale(problem.demand,cfg.demand_mu,cfg.reserve_radius_profile,phase)
            x[2:4]+=radius*point
            local_anchor=centers[int(np.argmin(abs(phases-phase)))]
            query=physics.constant(x[:2],x[2:4],branch_anchor=local_anchor)
            if compute_jacobian:
                m, J = physical_rows(physics, x, query)
                jac.extend(J @ chain)
            else:
                m, fields = _physical_values_and_fields(physics, x, query)
                context = physical_jacobian_context(query, fields)
                physical_entries["reserve_witness"].append((x, context, chain))
            vals.extend(m)
            ledger.extend(labels("reserve_witness",phase,point))
        add("reserve_witness",vals,jac if compute_jacobian else None,ledger)
    terminal,J=sample(1)
    add("horizontal_progress",[terminal["px_m"]-cfg.terminal_px_min_m],[J["px_m"]])
    if physics.params.minimum_speed_mps > .5:
        vals=[];jac=[]
        for phase in np.linspace(0,1,cfg.mesh_points):
            s,S=sample(phase); vals.append(s["V_mps"]-physics.params.minimum_speed_mps);jac.append(S["V_mps"])
        add("minimum_speed",vals,jac)
    phases=np.unique(np.r_[np.linspace(0,1,max(33,4*cfg.mesh_points+1)),problem.extra_path_times])
    vals=[]; jac=[]
    for phase in phases:
        s,S=sample(phase);vals.append(s["h_m"]);jac.append(S["h_m"])
    if cfg.minimum_height_limit_m is not None:
        add("height_lower",np.asarray(vals)-cfg.minimum_height_limit_m,jac)
    if cfg.maximum_height_limit_m is not None:
        add("height_upper",cfg.maximum_height_limit_m-np.asarray(vals),-np.asarray(jac))
    if cfg.objective_kind=="minimum_max_height_drop":
        Dj=np.zeros(n); Dj[-1]=10
        add("height_drop_epigraph",float(q[-1])*10-cfg.initial_height_m+np.asarray(vals),np.asarray(jac)+Dj)
    if problem.objective_stage=="secondary":
        add("secondary_primary_limit",[problem.primary_best+cfg.primary_tolerance-problem.primary_objective_value(q)],
            [-problem.objective_jacobian(q)/cfg.primary_solver_factor])
    problem._last_inequality_family_summary={name:{"row_count":len(v),"minimum_margin":float(min(v)),
        "max_violation":max(0,-float(min(v)))} for name,v,_J in families}
    problem._chain_row_metadata=metadata
    problem._chain_jacobian_families = families
    problem._chain_physical_entries = physical_entries
    values = np.concatenate([v for _name, v, _J in families])
    jacobian = np.vstack([J for _name, _v, J in families]) if compute_jacobian else None
    return values, jacobian


def flat_constraints_jacobian(problem, q):
    """Build the chain Jacobian from root/branch results cached by constraint values."""
    if getattr(problem, "_chain_cache_key", None) != problem._decision_key(q):
        raise RuntimeError("lazy constraint Jacobian does not match the last evaluated decision")
    families = getattr(problem, "_chain_jacobian_families", None)
    entries = getattr(problem, "_chain_physical_entries", None)
    if families is None or entries is None:
        raise RuntimeError("constraint values must be evaluated before their lazy Jacobian")
    blocks = []
    for name, values, jacobian in families:
        if jacobian is not None:
            blocks.append(jacobian)
            continue
        rows = []
        for local_values, context, chain in entries.get(name, ()):
            alpha, model_valid, signs = context
            local = physical_jacobian_from_context(
                problem.physics, local_values, alpha, model_valid, signs,
            )
            rows.extend(local @ chain)
        blocks.append(np.asarray(rows, dtype=float).reshape(len(values), -1))
    return np.vstack(blocks)
