"""Constant-maneuver capability: transition corridors, maneuver sets and capability profiles along references.

Every point is capability.maneuver.classify(physics, y, a): the inverse map with
all maneuver derivatives zero, classified feasible / infeasible (with the binding
constraint) / unknown / out of domain.

  corridors      (V, gamma) grids for fixed maneuvers (n_x, n_z)
  maneuver_sets  (n_x, n_z) grids for fixed states (V, gamma)
  profiles       along each reference: first-exit radius from the reference maneuver for every direction
                 (capability.maneuver.first_exit_radius), and full (n_x, n_z) sections at selected phases

One run = one config, configs/studies/capability/<run_id>.json:

    {
      "model_source": "results/dynamic_recovery_20261022/parameters.json",
      "corridors": {"V_mps": {"start": 0.5, "stop": 22, "step": 0.1}, "gamma_deg": {"start": -30, "stop": 90, "step": 1},
                    "maneuvers": [[-0.4, -0.4], [0, 0]]},
      "maneuver_sets": {"states": [[3, 60], [12, 0]], "a_axis": {"start": -1, "stop": 1, "step": 0.01}},
      "profiles": {"references": {"height_integral__forward": {"saved": "results/.../REF__Jh__forward__r000.json"},
                                  "shortest_time__backward": {"reference_ocp": "configs/studies/reference_ocp/<run>.json",
                                                               "case": "backward_T0_6"}},
                   "phases": {"start": 0.025, "stop": 0.975, "step": 0.025}, "section_phases": [0.2, 0.5, 0.8],
                   "directions_deg": {"start": 0, "stop": 359, "step": 1},
                   "radial_step": 0.025, "max_radius": 1.0, "bisections": 12}
    }

    run.py capability run     --config configs/studies/capability/<run_id>.json [-- --workers 14 --parts corridors,profiles]
    run.py capability figures --config ...
    run.py capability summary --config ...

Results: results/capability/<run_id>/{corridor/, maneuver_set/, profiles/, records/}.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.common import (ensure_import_paths, finish_run_record, read_json, save_json, spawn_workers,
                                start_run_record, study_run)
ensure_import_paths()
if str(ROOT/'src') in sys.path:
    sys.path.remove(str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'src'))
import numpy as np

TOPIC = 'capability'
PARTS = ('corridors', 'maneuver_sets', 'c0_projection', 'profiles')
SOURCES = ('src/dr_tailsitter/capability/maneuver.py', 'src/dr_tailsitter/capability/correction.py', 'src/dr_tailsitter/aircraft/physics.py',
           'src/dr_tailsitter/aircraft/inverse.py')


def grid(axis):
    """Axis from {"start", "stop", "step"} (stop included) or an explicit list, rounded to 4 decimals as saved."""
    if isinstance(axis, dict):
        return np.round(np.arange(axis['start'], axis['stop']+axis['step']*1e-3, axis['step']), 4)
    return np.asarray(axis, float)


def physics(spec):
    from experiments.config import make_physics
    if 'model_config' in spec:
        data = read_json(ROOT/spec['model_config'])
    else:
        data = read_json(ROOT/spec['model_source'])['model']
    if spec.get('physics_overrides'):
        data = {**data, 'physics': {**data.get('physics', {}), **spec['physics_overrides']}}
    return make_physics(ROOT, data)


def load_reference(spec, name, p):
    """A profile reference: a saved reference payload, or one case of a reference-OCP run rebuilt from its q."""
    from experiments.references import restore_reference
    source = spec['profiles']['references'][name]
    if 'saved' in source:
        return restore_reference(read_json(ROOT/source['saved']), p)
    from dataclasses import replace
    from experiments.config import load_config, make_demand, make_ocp_config
    from dr_tailsitter.ocp.transcription import DirectTranscription
    run = read_json(ROOT/source['reference_ocp'])
    _, run_id, _ = study_run('reference_ocp', ROOT/source['reference_ocp'])
    case = read_json(ROOT/'docs/data/reference_ocp'/run_id/(source['case']+'.json'))
    data = load_config(ROOT/run['model_config'])
    if run.get('physics_overrides'):
        data['physics'] = {**data.get('physics', {}), **run['physics_overrides']}
    if 'stages' in case:
        st = case['stages'][-1]
        direction = case['case']['direction']
        q = np.asarray(st['q'])
        extra = dict(spline_intervals=st['intervals'])
    else:
        direction = case['direction']
        q = np.asarray(case['q'])
        extra = {}
    cfg = replace(make_ocp_config(data), direction=direction, **run.get('overrides', {}), **extra)
    return DirectTranscription(p, make_demand(data), cfg).reference_from_q(
        q, planner_status='reference_ocp', evaluate_inverse=True, metadata={})


def classify_grid(p, points, shape):
    from dr_tailsitter.capability.maneuver import classify
    res = np.array([classify(p, y, a) for y, a in points], dtype=float).reshape(*shape, 4)
    return dict(code=res[..., 0].astype(np.int8), binding=res[..., 1].astype(np.int8),
                margin=res[..., 2].astype(np.float32), e1=res[..., 3].astype(np.int8))


def corridor_job(spec, out, index):
    c = spec['corridors']
    a = tuple(c['maneuvers'][index])
    v_axis, g_axis = grid(c['V_mps']), grid(c['gamma_deg'])
    points = [((v, math.radians(g)), a) for g in g_axis for v in v_axis]
    np.savez_compressed(out/'corridor'/f'{index:02d}.npz',
                        **classify_grid(physics(spec), points, (len(g_axis), len(v_axis))),
                        V_mps=v_axis, gamma_deg=g_axis)
    save_json(out/'corridor'/f'{index:02d}.json', dict(maneuver=a))


def maneuver_set_axes(m):
    if 'nx_axis' in m and 'nz_axis' in m:
        return grid(m['nx_axis']), grid(m['nz_axis'])
    ax = grid(m['a_axis'])
    return ax, ax


def maneuver_set_job(spec, out, index):
    m = spec['maneuver_sets']
    v, g = m['states'][index]
    nx_axis, nz_axis = maneuver_set_axes(m)
    points = [((v, math.radians(g)), (nx, nz)) for nz in nz_axis for nx in nx_axis]
    np.savez_compressed(out/'maneuver_set'/f'{index:02d}.npz',
                        **classify_grid(physics(spec), points, (len(nz_axis), len(nx_axis))),
                        nx=nx_axis, nz=nz_axis)
    save_json(out/'maneuver_set'/f'{index:02d}.json', dict(state=(v, g)))


def c0_projection_job(spec, out, index):
    """Evaluate C0 existence and best constant-maneuver margin across an (nx, nz) bank at one gamma."""
    from dr_tailsitter.capability.maneuver import CODES, classify
    c0 = spec['c0_projection']
    p = physics(spec)
    v_axis = grid(c0['V_mps'])
    g_axis = grid(c0['gamma_deg'])
    g = float(g_axis[index])
    g_rad = math.radians(g)
    nx_axis, nz_axis = grid(c0['nx_axis']), grid(c0['nz_axis'])
    bank = [(float(nx), float(nz)) for nz in nz_axis for nx in nx_axis]
    nv, nb = len(v_axis), len(bank)
    feas_cnt = np.zeros(nv, dtype=np.int32)
    valid_cnt = np.zeros(nv, dtype=np.int32)
    best_code = np.full(nv, CODES['unknown'], dtype=np.int8)
    best_binding = np.zeros(nv, dtype=np.int8)
    best_margin = np.full(nv, np.nan, dtype=np.float32)
    best_nx = np.full(nv, np.nan, dtype=np.float32)
    best_nz = np.full(nv, np.nan, dtype=np.float32)
    for iv, v in enumerate(v_axis):
        res = np.array([classify(p, (float(v), g_rad), a) for a in bank], dtype=float)
        codes = res[:, 0].astype(np.int8)
        bindings = res[:, 1].astype(np.int8)
        margins = res[:, 2]
        if (codes == CODES['out_of_domain']).all():
            best_code[iv] = CODES['out_of_domain']
            continue
        fc = int((codes == CODES['feasible']).sum())
        vc = int(((codes == CODES['feasible']) | (codes == CODES['infeasible'])).sum())
        feas_cnt[iv] = fc
        valid_cnt[iv] = vc
        finite_idx = np.flatnonzero(np.isfinite(margins))
        if finite_idx.size > 0:
            j = int(finite_idx[np.argmax(margins[finite_idx])])
            best_margin[iv] = float(margins[j])
            best_code[iv] = CODES['feasible'] if fc > 0 else CODES['infeasible']
            best_binding[iv] = int(bindings[j])
            best_nx[iv] = bank[j][0]
            best_nz[iv] = bank[j][1]
        elif fc > 0:
            j = int(np.flatnonzero(codes == CODES['feasible'])[0])
            best_code[iv] = CODES['feasible']
            best_nx[iv] = bank[j][0]
            best_nz[iv] = bank[j][1]
        elif vc > 0:
            j = int(np.flatnonzero(codes == CODES['infeasible'])[0])
            best_code[iv] = CODES['infeasible']
            best_binding[iv] = int(bindings[j])
    np.savez_compressed(
        out/'c0_projection'/f'{index:03d}.npz',
        gamma_deg=np.float32(g), V_mps=v_axis, total_maneuvers=np.int32(nb),
        feasible_count=feas_cnt, valid_root_count=valid_cnt,
        best_code=best_code, best_binding=best_binding, best_margin=best_margin,
        best_nx=best_nx, best_nz=best_nz,
    )


def reference_sample(spec, name, phase, p):
    ref = load_reference(spec, name, p)
    s = ref.at_time(phase*ref.Tf_s, include_inverse=False)
    return ref, np.array([s['V_mps'], s['gamma_rad']]), np.array([s['nx'], s['nz']])


def section(out, name, phase, p, y, a0, prof):
    from dr_tailsitter.capability.maneuver import section_axes
    margin = float(prof.get('section_margin', 1.2))
    half_width = float(prof.get('section_half_width', 1.0))
    nx_axis, nz_axis = section_axes(a0, half_width=half_width, margin=margin)
    points = [(y, (nx, nz)) for nz in nz_axis for nx in nx_axis]
    np.savez_compressed(out/'profiles'/f'{name}_section_p{phase:.3f}.npz',
                        **classify_grid(p, points, (len(nz_axis), len(nx_axis))), nx=nx_axis, nz=nz_axis, y=y, a_reference=a0)


def reference_trace_job(spec, out, name):
    """Sample full reference states, commands and normalized margins along a trajectory."""
    p = physics(spec)
    ref = load_reference(spec, name, p)
    phases = np.linspace(0., 1., int(spec['profiles'].get('trace_points', 201)))
    t_grid = phases*ref.Tf_s
    samples = ref.samples_at_times(t_grid, include_inverse=True)
    tmax = float(p.params.thrust_max_N)
    tmin = float(p.params.thrust_min_N)
    dmin = float(p.config.elevator_min_deg)
    dmax = float(p.config.elevator_max_deg)
    drate = float(p.config.elevator_rate_limit_degps or 300.0)
    cols = ('V_mps', 'gamma_rad', 'nx', 'nz', 'theta_rad', 'q_radps', 'alpha_rad',
            'thrust_N', 'thrust_command_N', 'elevator_deg', 'elevator_command_deg', 'delta_dot_degps')
    data = {k: np.array([float(s.get(k, math.nan)) for s in samples], dtype=float) for k in cols}
    # Normalized margins (positive = inside bound, unit = 80 N thrust / 50 deg elevator / 300 deg/s rate)
    m_tc_up = (tmax - data['thrust_command_N']) / 80.0
    m_tc_lo = (data['thrust_command_N'] - tmin) / 80.0
    m_t_up = (tmax - data['thrust_N']) / 80.0
    m_t_lo = (data['thrust_N'] - tmin) / 80.0
    m_d_up = np.radians(dmax - data['elevator_deg']) / math.radians(50.0)
    m_d_lo = np.radians(data['elevator_deg'] - dmin) / math.radians(50.0)
    m_dc_up = np.radians(dmax - data['elevator_command_deg']) / math.radians(50.0)
    m_dc_lo = np.radians(data['elevator_command_deg'] - dmin) / math.radians(50.0)
    m_drate = (drate - np.abs(data['delta_dot_degps'])) / 300.0
    stack = np.column_stack((m_t_lo, m_t_up, m_tc_lo, m_tc_up, m_d_lo, m_d_up, m_dc_lo, m_dc_up, m_drate))
    valid_row = np.isfinite(stack).any(axis=1)
    min_margin = np.full(stack.shape[0], math.nan, dtype=float)
    min_idx = np.full(stack.shape[0], -1, dtype=np.int8)
    if valid_row.any():
        min_margin[valid_row] = np.nanmin(stack[valid_row], axis=1)
        min_idx[valid_row] = np.nanargmin(stack[valid_row], axis=1).astype(np.int8)
    np.savez_compressed(
        out/'profiles'/f'{name}_trace.npz',
        phase=phases, t_s=t_grid, Tf_s=np.float64(ref.Tf_s), thrust_max_N=np.float64(tmax),
        m_thrust_upper=m_t_up, m_thrust_lower=m_t_lo,
        m_thrust_cmd_upper=m_tc_up, m_thrust_cmd_lower=m_tc_lo,
        m_elev_upper=m_d_up, m_elev_lower=m_d_lo,
        m_elev_cmd_upper=m_dc_up, m_elev_cmd_lower=m_dc_lo,
        m_elev_rate=m_drate, min_margin=min_margin, min_idx=min_idx,
        **data,
    )


def profile_job(spec, out, name, phase):
    from dr_tailsitter.capability.maneuver import CODES, classify, first_exit_radius
    prof = spec['profiles']
    p = physics(spec)
    ref, y, a0 = reference_sample(spec, name, phase, p)
    directions = grid(prof['directions_deg'])
    center = classify(p, y, a0)
    radii, exits = np.full(len(directions), np.nan), np.full(len(directions), -2, int)
    if center[0] == CODES['feasible']:
        for i, phi in enumerate(directions):
            d = np.array([math.cos(math.radians(phi)), math.sin(math.radians(phi))])
            radii[i], exits[i] = first_exit_radius(p, y, a0, d, step=prof.get('radial_step', .025),
                                                   max_radius=prof.get('max_radius', 1.),
                                                   bisections=prof.get('bisections', 12))
    if any(abs(phase-x) < 1e-9 for x in prof.get('section_phases', ())):
        section(out, name, phase, p, y, a0, prof)
    save_json(out/'profiles'/f'{name}_p{phase:.3f}.json',
              dict(name=name, phase=phase, t_s=phase*ref.Tf_s, Tf_s=ref.Tf_s, y=y, a_reference=a0,
                   center_code=int(center[0]), center_margin=center[2], directions_deg=directions,
                   radius=radii, exit_code=exits))


def jobs(spec, out, config_path, parts):
    me = [sys.executable, '-B', __file__, 'job', '--config', str(config_path)]
    out_jobs = []
    if 'corridors' in parts and 'corridors' in spec:
        out_jobs += [(f'corridor_{i:02d}', me+['--kind', 'corridor', '--index', str(i)])
                     for i in range(len(spec['corridors']['maneuvers']))]
    if 'maneuver_sets' in parts and 'maneuver_sets' in spec:
        out_jobs += [(f'maneuver_set_{i:02d}', me+['--kind', 'maneuver_set', '--index', str(i)])
                     for i in range(len(spec['maneuver_sets']['states']))]
    if 'c0_projection' in parts and 'c0_projection' in spec:
        g_axis = grid(spec['c0_projection']['gamma_deg'])
        out_jobs += [(f'c0_proj_{i:03d}', me+['--kind', 'c0_projection', '--index', str(i)])
                     for i in range(len(g_axis))
                     if not (out/'c0_projection'/f'{i:03d}.npz').exists()]
    if 'profiles' in parts and 'profiles' in spec:
        out_jobs += [(f'trace_{n}', me+['--kind', 'reference_trace', '--name', n])
                     for n in spec['profiles']['references']
                     if not (out/'profiles'/f'{n}_trace.npz').exists()]
        out_jobs += [(f'profile_{n}_{ph:.3f}', me+['--kind', 'profile', '--name', n, '--phase', str(ph)])
                     for n in spec['profiles']['references'] for ph in grid(spec['profiles']['phases'])
                     if not (out/'profiles'/f'{n}_p{ph:.3f}.json').exists()]
    return out_jobs


def run(spec, out, config_path, workers, parts):
    for d in ('corridor', 'maneuver_set', 'c0_projection', 'profiles', 'records'):
        (out/d).mkdir(parents=True, exist_ok=True)
    save_json(out/'config.json', spec)
    record_dir = out/'records'/'_'.join(parts)
    record = start_run_record(record_dir, study=TOPIC, action='run', argv=sys.argv, config=spec, workers=workers,
                              sources=[Path(__file__), *(ROOT/s for s in SOURCES)])
    codes = spawn_workers(jobs(spec, out, config_path, parts), workers, out/'logs')
    finish_run_record(record_dir, record, exit_codes=codes)
    save_json(out/'run_record.json', record)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('action', choices=('run', 'job', 'figures', 'summary'))
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--parts', default=','.join(PARTS), help='comma-separated subset of ' + ', '.join(PARTS))
    ap.add_argument('--kind')
    ap.add_argument('--index', type=int)
    ap.add_argument('--name')
    ap.add_argument('--phase', type=float)
    a = ap.parse_args(argv)
    spec, _, out = study_run(TOPIC, a.config)
    if a.action == 'run':
        run(spec, out, a.config, a.workers, [x for x in a.parts.split(',') if x])
    elif a.action == 'job':
        {'corridor': lambda: corridor_job(spec, out, a.index),
         'maneuver_set': lambda: maneuver_set_job(spec, out, a.index),
         'c0_projection': lambda: c0_projection_job(spec, out, a.index),
         'reference_trace': lambda: reference_trace_job(spec, out, a.name),
         'profile': lambda: profile_job(spec, out, a.name, a.phase)}[a.kind]()
    elif a.action == 'figures':
        from analysis.capability import figures
        figures(spec, out)
    else:
        from analysis.capability import summary
        summary(spec, out)


if __name__ == '__main__':
    main()
