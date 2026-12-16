#!/usr/bin/env python
"""Collect the application runs of jpca_v6 runs/app_v2_sa3 (read-only):
  C16_traj_s1 (dt 0.5 fs, 40 steps), C16_traj_half (dt 0.25 fs, 20 steps), C20_traj_s1_mz1024 (dt 0.5 fs,
  40 steps), and the C16 S0/S1 minimisations (C16_opt_s1_meci phases S0MIN,
  S1MIN; the MECI phase is not used).
Writes APPS_SUMMARY.json, traj_<name>.csv and prints a summary. Light (seconds).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path('build/apps')
HERE.mkdir(parents=True, exist_ok=True)
A = Path('data/runs/app_v2_sa3')
EH_EV = 27.211386245988
TRAJ = ['C16_traj_s1', 'C16_traj_half', 'C20_traj_s1_mz1024']


def traj(name):
    p = A / name / 'traj_state.json'
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    rows = d['rows']
    if not rows:
        return dict(name=name, complete=d.get('complete'), n_rows=0, note='no completed step'), np.zeros(0), np.zeros(0)
    t = np.array([r['t_fs'] for r in rows])
    et = np.array([r['e_tot'] for r in rows])
    ek = np.array([r['e_kin'] for r in rows])
    gap = np.array([r['gap_eV'] for r in rows])
    out = dict(name=name, settings={k: d['settings'].get(k) for k in ('nsteps', 'dt_fs', 'state', 'nroots', 'state_m', 'mz',
                                                                      'tol', 'accept_tol', 'max_iter', 'deriv_tol')},
               complete=d.get('complete'), n_rows=len(rows), t_end_fs=float(t[-1]), summary=d.get('summary'))
    out['e_tot_drift_Eh'] = float(et[-1] - et[0])
    out['e_tot_max_dev_Eh'] = float(np.max(np.abs(et - et[0])))
    out['e_kin_end_Eh'] = float(ek[-1])
    out['e_kin_max_Eh'] = float(ek.max())
    out['gap_eV_min'] = float(gap.min())
    out['gap_eV_at_min_t'] = float(t[gap.argmin()])
    out['gap_eV_after_5fs_range'] = [float(gap[t >= 5].min()), float(gap[t >= 5].max())] if (t >= 5).any() else None
    ov = [min(r['overlap_diag_abs']) for r in rows if r.get('overlap_diag_abs')]
    out['min_overlap_diag_abs'] = float(min(ov)) if ov else None
    sv = [r.get('overlap_sigma_min') for r in rows if r.get('overlap_sigma_min') is not None]
    out['min_overlap_sigma_min'] = float(min(sv)) if sv else None
    flips = sum(1 for r in rows if r.get('root_signs') and any(s < 0 for s in r['root_signs']))
    out['steps_with_sign_flip'] = flips
    it = {k: [r['iterations'][k] for r in rows if r.get('iterations') and k in r['iterations']] for k in ('g1', 'nac')}
    res = {k: [r['residuals'][k] for r in rows if r.get('residuals') and k in r['residuals']] for k in ('g1', 'nac')}
    out['iterations'] = {k: dict(mean=float(np.mean(v)), min=int(min(v)), max=int(max(v)), first=int(v[0])) for k, v in it.items() if v}
    out['residuals'] = {k: dict(max=float(max(v)), median=float(np.median(v)), first=float(v[0])) for k, v in res.items() if v}
    ini = {k: [r['initial_residuals'][k] for r in rows[1:] if r.get('initial_residuals') and k in r['initial_residuals']] for k in ('g1', 'nac')}
    out['warm_start_initial_residuals'] = {k: dict(median=float(np.median(v)), max=float(max(v))) for k, v in ini.items() if v}
    wall = np.array([r['point_wall_s'] for r in rows if r.get('point_wall_s')])
    out['wall_per_step_s'] = dict(first=float(wall[0]), median=float(np.median(wall[1:])) if len(wall) > 1 else None,
                                  max=float(wall.max()), total_h=float(wall.sum() / 3600))
    bla = np.array([r['geometry']['central_bla_angstrom'] for r in rows])
    mb = np.array([r['geometry']['mean_bla_angstrom'] for r in rows])
    cb = np.array([r['geometry']['central_bond_angstrom'] for r in rows])
    out['central_bla_A'] = dict(start=float(bla[0]), min=float(bla.min()), t_min=float(t[bla.argmin()]), end=float(bla[-1]))
    out['mean_bla_A'] = dict(start=float(mb[0]), min=float(mb.min()), t_min=float(t[mb.argmin()]), end=float(mb[-1]))
    out['central_bond_A'] = dict(start=float(cb[0]), min=float(cb.min()), max=float(cb.max()))
    rev = [r['geometry'].get('n_reversed_delta') for r in rows]
    out['max_n_reversed_bonds'] = int(max(x for x in rev if x is not None))
    out['t_first_reversal_fs'] = next((float(r['t_fs']) for r in rows if (r['geometry'].get('n_reversed_delta') or 0) > 0), None)
    nn = np.array([r.get('nac_norm') or np.nan for r in rows])
    out['nac_norm'] = dict(start=float(nn[0]), max=float(np.nanmax(nn)), t_max=float(t[np.nanargmax(nn)]))
    pairs = [(r['t_fs'], r['tdc_overlap_01'], r['tdc_analytic_mid_01']) for r in rows
             if r.get('tdc_overlap_01') is not None and r.get('tdc_analytic_mid_01') is not None]
    if pairs:
        a = np.array([p[1] for p in pairs])
        b = np.array([p[2] for p in pairs])
        out['tdc'] = dict(n=len(pairs), max_abs_diff=float(np.max(np.abs(a - b))),
                          max_abs_value=float(np.max(np.abs(b))),
                          rel_rms=float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2))),
                          corr=float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else None)
    out['final_pop_S0'] = rows[-1].get('pop_S0')
    out['max_p_hop'] = float(max((r.get('p_hop_S1_to_S0') or 0) for r in rows))
    with open(HERE / f'traj_{name}.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t_fs', 'E0', 'E1', 'E2', 'e_kin', 'e_tot', 'gap_eV', 'central_bla_A', 'mean_bla_A', 'central_bond_A',
                    'nac_norm', 'v_dot_nac', 'tdc_overlap_01', 'tdc_analytic_mid_01', 'pop_S0', 'p_hop', 'it_g1', 'it_nac',
                    'r_g1', 'r_nac', 'min_ovl', 'wall_s'])
        for r in rows:
            e = r['e_states']
            w.writerow([r['t_fs'], e[0], e[1], e[2], r['e_kin'], r['e_tot'], r['gap_eV'], r['geometry']['central_bla_angstrom'],
                        r['geometry']['mean_bla_angstrom'], r['geometry']['central_bond_angstrom'], r.get('nac_norm'),
                        r.get('v_dot_nac'), r.get('tdc_overlap_01'), r.get('tdc_analytic_mid_01'), r.get('pop_S0'),
                        r.get('p_hop_S1_to_S0'), (r.get('iterations') or {}).get('g1'), (r.get('iterations') or {}).get('nac'),
                        (r.get('residuals') or {}).get('g1'), (r.get('residuals') or {}).get('nac'),
                        min(r['overlap_diag_abs']) if r.get('overlap_diag_abs') else None, r.get('point_wall_s')])
    return out, t, et


def main():
    res = {}
    series = {}
    for n in TRAJ:
        o = traj(n)
        if o:
            res[n], series[n] = o[0], (o[1], o[2])
    # integrator check: C16 dt 0.5 vs 0.25 fs over the common 5 fs
    if 'C16_traj_s1' in series and 'C16_traj_half' in series:
        (t1, e1), (t2, e2) = series['C16_traj_s1'], series['C16_traj_half']
        tc = min(t1[-1], t2[-1])
        d1 = float(e1[np.argmin(np.abs(t1 - tc))] - e1[0])
        d2 = float(e2[np.argmin(np.abs(t2 - tc))] - e2[0])
        m1 = float(np.max(np.abs(e1[t1 <= tc + 1e-9] - e1[0])))
        m2 = float(np.max(np.abs(e2[t2 <= tc + 1e-9] - e2[0])))
        res['integrator_check_C16'] = dict(t_common_fs=float(tc), drift_dt0p5_Eh=d1, drift_dt0p25_Eh=d2,
                                           ratio=d1 / d2 if d2 else None, maxdev_dt0p5_Eh=m1, maxdev_dt0p25_Eh=m2)
    # minimisations
    s = json.loads((A / 'C16_opt_s1_meci' / 'SUMMARY.json').read_text())
    opt = {}
    for ph in s['phases']:
        if ph['phase'] not in ('S0MIN', 'S1MIN'):
            continue
        e = ph['e_states']
        opt[ph['phase']] = dict(converged=ph.get('converged'), steps=ph.get('steps'), e_states=e,
                                gap_eV=(e[1] - e[0]) * EH_EV, gap20_eV=(e[2] - e[0]) * EH_EV,
                                central_bond=ph.get('central_bond'), bla_delta=ph.get('bla_delta'),
                                extra={k: v for k, v in ph.items() if k not in ('phase', 'converged', 'steps', 'e_states',
                                                                               'central_bond', 'bla_delta')})
    res['C16_minimisations'] = opt
    (HERE / 'APPS_SUMMARY.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1)[:12000])


if __name__ == '__main__':
    main()
