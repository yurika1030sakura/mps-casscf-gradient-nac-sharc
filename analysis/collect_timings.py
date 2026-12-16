#!/usr/bin/env python
"""Measured cost of every calculation that enters the jpca_v7 manuscript (read-only on all inputs).

Rows (wall times are measured, not estimated):
  prod      derivatives from a zero response (jpca_v6 runs/prod_20261211, runs/C16_Mz, FCI benchmark C12):
            time to the first iterate that meets the production stop (rho <= 1e-5, or derivative change
            < 1e-6 between iterates with rho <= 1e-3), the iterate's rho, the job's peak memory and threads
  ref       SA-DMRG-CASSCF reference builds (M = 256) from the default guess
  fci       FCI-based SA-CASSCF route (C12H14): CASSCF + three CP-SA-CASSCF derivatives
  traj      per-step cost of the S1 trajectories (warm-started reference + S1 gradient + NAC; responses in parallel)
  opt       per-step cost of the C16 S0/S1 minimisations (warm-started reference + one gradient)
Job identifiers and CPU models are available separately in the timing archive.
Writes TIMINGS.json / TIMINGS.csv and prints them.
"""
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
A = Path('.')
V6 = A / 'data'
import fdlib as F  # noqa: E402

HERE = Path('build/timings')
HERE.mkdir(parents=True, exist_ok=True)
PROD = V6 / 'runs/prod_20261211'


def prod_row(system, quantity, mz, d, tol=1e-5):
    run = F.read_prod_run(d)
    its = run.get('iterates', [])
    prev = None
    for it in its:
        v = it['value']
        if quantity == 'nac_01' and prev is not None and np.linalg.norm(v + prev) < np.linalg.norm(v - prev):
            v = -v
        it['change'] = None if prev is None else float(np.max(np.abs(v - prev)))
        prev = v
    # production stop: first iterate with rho <= tol; if the residual never reaches tol (stall above it), the first
    # iterate whose derivative changed by < 1e-6 from the previous one, provided rho <= 1e-3
    stop = next((it for it in its if it['r'] <= tol), None)
    if stop is None:
        stop = next((it for it in its if it['change'] is not None and it['change'] < 1e-6 and it['r'] <= 1e-3), None)
    # setup + RHS time = wall before the first iteration (iterations.jsonl iteration 0)
    per = run.get('per_iteration', [])
    t0 = next((x['wall_since_start_s'] for x in per if x.get('iteration') == 0), None)
    return dict(kind='prod', system=system, quantity=quantity, M=256, Mz=mz, dir=str(d), job=run.get('job'),
                host=(run.get('host') or '').split('.')[0], threads=run.get('threads'),
                stop_iteration=None if stop is None else stop['iteration'],
                stop_rho=None if stop is None else stop['r'],
                stop_rule=None if stop is None else ('rho' if stop['r'] <= tol else 'derivative change'),
                wall_to_stop_min=None if stop is None else stop['wall_since_start_s'] / 60,
                setup_rhs_min=None if t0 is None else t0 / 60,
                peak_rss_gib=run.get('peak_rss_gib'), job_total_wall_min=(run.get('total_wall_s') or 0) / 60,
                job_stop_reason=run.get('stop_reason'), final_rho=run.get('final_r'),
                iterates=[dict(iteration=i['iteration'], rho=i['r'], t_min=i['wall_since_start_s'] / 60, change=i.get('change'))
                          for i in its])


def main():
    rows = []
    # ---------------- production derivatives
    for sysn, q, mz, d in [('C16H18', 'grad_s0', 512, PROD / 'C16_S0_Mz512'),
                           ('C16H18', 'grad_s0', 1024, V6 / 'runs/C16_Mz/Mz1024'),
                           ('C16H18', 'grad_s1', 512, PROD / 'C16_S1_Mz512'),
                           ('C16H18', 'grad_s1', 1024, PROD / 'C16_S1_Mz1024'),
                           ('C16H18', 'nac_01', 512, PROD / 'C16_NAC_Mz512'),
                           ('C16H18', 'nac_01', 1024, PROD / 'C16_NAC_Mz1024'),
                           ('C20H22', 'grad_s0', 1024, PROD / 'C20_S0_Mz1024'),
                           ('C20H22', 'grad_s1', 512, PROD / 'C20_S1_Mz512'),
                           ('C20H22', 'grad_s1', 1024, PROD / 'C20_S1_Mz1024'),
                           ('C20H22', 'nac_01', 512, PROD / 'C20_NAC_Mz512'),
                           ('C20H22', 'nac_01', 1024, PROD / 'C20_NAC_Mz1024')]:
        if (d / 'result.json').exists() or list(d.glob('*/result.json')):
            rows.append(prod_row(sysn, q, mz, d))
    # ---------------- C12: FCI route and DMRG production (FCI benchmark job 1628237)
    B = V6 / 'runs/fci_benchmark_20261211'
    fc = json.loads((B / 'FCI_COMPARISON.json').read_text())['systems'][0]
    c12host = []
    ft = fc['fci_timing']
    rows.append(dict(kind='fci', system='C12H14', quantity='CASSCF + grad_s0 + nac_01 + grad_s1 (FCI-based)',
                     threads=fc.get('fci_threads'), host=','.join(sorted(set(c12host))),
                     parts_min={k: v['wall_s'] / 60 for k, v in ft.items() if isinstance(v, dict) and 'wall_s' in v},
                     total_min=sum(v['wall_s'] for v in ft.values() if isinstance(v, dict) and 'wall_s' in v) / 60,
                     peak_rss_gib=max(v.get('peak_rss_gib') or 0 for v in ft.values() if isinstance(v, dict))))
    for lab in ('dmrg_s0', 'dmrg_s1', 'dmrg_nac'):
        d = B / 'C12_sto3g' / lab
        if d.exists():
            q = {'dmrg_s0': 'grad_s0', 'dmrg_s1': 'grad_s1', 'dmrg_nac': 'nac_01'}[lab]
            r = prod_row('C12H14', q, 1024, d)
            r['host'] = r['host'] or ','.join(sorted(set(c12host)))
            rows.append(r)
    # ---------------- SA-DMRG-CASSCF references from the default guess
    for s in json.loads((B / 'FCI_COMPARISON.json').read_text())['systems']:
        if '6-31G' in s['name']:
            continue                           # C12 6-31G(d) benchmark incomplete; not used in the manuscript
        refdir = Path(s['reference'])
        rr = F.jload(refdir / 'result.json') or {}
        dr = s.get('dmrg_reference') or {}
        rows.append(dict(kind='ref', system=s['name'].split()[0], quantity='SA-DMRG-CASSCF reference, M=256 (build from default guess)',
                         wall_min=(dr.get('build_wall_s') or 0) / 60 or None, threads=dr.get('threads'),
                         peak_rss_gib=dr.get('max_rss_gib'),
                         host=((rr.get('runtime') or {}).get('host') or '').split('.')[0] or None,
                         job=rr.get('job') or (rr.get('runtime') or {}).get('slurm_job_id'), engine_commit=rr.get('commit'),
                         dir=str(refdir)))
    rc = A / 'inputs/C20'
    r20 = F.jload(rc / 'result.json') or {}
    rows.append(dict(kind='ref', system='C20H22', quantity='SA-DMRG-CASSCF reference, M=256', wall_min=r20.get('wall_s', 0) / 60,
                     threads=(r20.get('arguments') or {}).get('threads'), peak_rss_gib=(r20.get('max_rss_KiB') or 0) / 1024 ** 2,
                     job=r20.get('job'), dir=str(rc)))
    # ---------------- trajectories: per-step parts
    APP = V6 / 'runs/app_v2_sa3'
    for name, sysn in (('C16_traj_s1', 'C16H18'), ('C16_traj_half', 'C16H18'), ('C20_traj_s1_mz1024', 'C20H22')):
        st = json.loads((APP / name / 'traj_state.json').read_text())
        ref_w, g_w, n_w, step_w, g_pk, n_pk, g_it, n_it = [], [], [], [], [], [], [], []
        for pr in sorted(glob.glob(str(APP / name / 'steps/t*/point_result.json'))):
            p = json.loads(Path(pr).read_text())
            if p['step'] == 't0000':
                continue                       # first point: cold responses (benchmarked separately)
            ref_w.append(p.get('ref_build_wall_s'))
            qs = p.get('quantities') or {}
            if 'g1' in qs:
                g_w.append(qs['g1'].get('total_wall_s')); g_pk.append(qs['g1'].get('peak_rss_gib')); g_it.append(qs['g1'].get('iterations'))
            if 'nac' in qs:
                n_w.append(qs['nac'].get('total_wall_s')); n_pk.append(qs['nac'].get('peak_rss_gib')); n_it.append(qs['nac'].get('iterations'))
            step_w.append(p.get('point_wall_s_this_run'))
        med = lambda v: float(np.median([x for x in v if x is not None])) if v else None
        hosts = []
        rows.append(dict(kind='traj', system=sysn, quantity=f"S1 trajectory step ({name}, dt {st['settings']['dt_fs']} fs, M_z {st['settings']['mz']})",
                         n_steps=len(step_w), threads=32,
                         threads_note='reference on all cores; S1 gradient and NAC responses in parallel with half each',
                         median_ref_min=med(ref_w) / 60, median_grad_min=med(g_w) / 60, median_nac_min=med(n_w) / 60,
                         median_step_min=med(step_w) / 60, max_step_min=max(x for x in step_w if x) / 60,
                         total_h=sum(x for x in step_w if x) / 3600,
                         peak_rss_gib=max(x for x in g_pk + n_pk if x is not None),
                         mean_iter_grad=float(np.mean(g_it)), mean_iter_nac=float(np.mean(n_it)),
                         host=','.join(sorted(set(hosts)))))
    # ---------------- optimisation steps (S0MIN, S1MIN phases only)
    opt = APP / 'C16_opt_s1_meci'
    ref_w, g_w, st_w, phases = [], [], [], {}
    for pr in sorted(glob.glob(str(opt / 'steps/*/point_result.json'))):
        p = json.loads(Path(pr).read_text())
        tag = Path(pr).parent.name
        ph = 'S0MIN' if 'S0' in tag.upper() else ('S1MIN' if 'S1' in tag.upper() else ('MECI' if 'MECI' in tag.upper() else tag))
        if ph == 'MECI':
            continue
        phases[ph] = phases.get(ph, 0) + 1
        ref_w.append(p.get('ref_build_wall_s'))
        for q in (p.get('quantities') or {}).values():
            g_w.append(q.get('total_wall_s'))
        st_w.append(p.get('point_wall_s_this_run'))
    if st_w:
        hosts = []
        rows.append(dict(kind='opt', system='C16H18', quantity='S0/S1 minimisation step (reference + gradient)',
                         points_by_phase=phases, threads=32,
                         median_ref_min=float(np.median([x for x in ref_w if x])) / 60,
                         median_grad_min=float(np.median([x for x in g_w if x])) / 60,
                         median_step_min=float(np.median([x for x in st_w if x])) / 60,
                         host=','.join(sorted(set(hosts)))))
    for r in rows:
        r.pop("host", None)
    (HERE / 'TIMINGS.json').write_text(json.dumps(rows, indent=1) + '\n')
    keys = ['kind', 'system', 'quantity', 'Mz', 'threads', 'stop_iteration', 'stop_rho', 'stop_rule', 'wall_to_stop_min',
            'setup_rhs_min', 'peak_rss_gib', 'wall_min', 'total_min', 'median_ref_min', 'median_grad_min', 'median_nac_min',
            'median_step_min', 'n_steps', 'job']
    with open(HERE / 'TIMINGS.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ('iterates', 'dir')})


if __name__ == '__main__':
    main()
