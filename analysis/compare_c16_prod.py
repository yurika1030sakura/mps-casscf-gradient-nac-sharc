#!/usr/bin/env python
"""C16H18 CAS(16,16) production derivatives (jpca_v6 runs/prod_20261211: S1 gradient and S0/S1 NAC at
M_z = 512 and 1024, from a zero response; S0 gradient at M_z = 512 for reference) versus
  (i)  the finite differences along q_BLA, q_cen, q_adj (24 independent endpoints, Richardson R_f):
       S0: candidate_v5/c16_gradient_summary.json; S1: data/C16/S1/fd.json;
       NAC: candidate_v5/c16_nac_summary.json;
  (ii) the tightly converged analytic vectors (S0 rho 2.35e-9: data/C16/S0/derivative.npz;
       S1 rho 2.28e-8: push_20261026/C16_precision_v1/standard/run_55420121; NAC rho 9.8e-9: data/C16/NAC/derivative.npz).
For every iterate: residual, wall time since start, directional errors, full-vector error, and the change of the
assembled derivative from the previous iterate (the derivative-change stop used in the applications: stop when
max |change| < 1e-6, accept rho <= 1e-3).  Read-only on inputs; writes C16_PROD_COMPARISON.{json,csv,txt}.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
A = Path('.')
V6 = A / 'data'
import fdlib as F  # noqa: E402

HERE = Path('build/c16_prod')
HERE.mkdir(parents=True, exist_ok=True)
PROD = V6 / 'runs/prod_20261211'
CELLS = {'S1_Mz512': ('C16_S1_Mz512', 'grad_s1'), 'S1_Mz1024': ('C16_S1_Mz1024', 'grad_s1'),
         'NAC_Mz512': ('C16_NAC_Mz512', 'nac_01'), 'NAC_Mz1024': ('C16_NAC_Mz1024', 'nac_01'),
         'S0_Mz512': ('C16_S0_Mz512', 'grad_s0')}
DIRS = ('bla', 'central_cc', 'single_cc')


def references():
    with np.load(A / 'inputs/C16/directions.npz') as z:
        q = {k: z[k].copy() for k in DIRS}
        coords = z['coords_bohr'].copy()
    s0 = json.loads((A / 'data/C16/S0/fd.json').read_text())['directions']
    s1 = json.loads((A / 'data/C16/S1/fd.json').read_text())['directions']
    nac = json.loads((A / 'data/C16/NAC/fd.json').read_text())['directions']
    fd = {'grad_s0': {k: dict(Rf=s0[k]['fine_Richardson_Eh_Bohr'],
                              res=max(abs(s0[k]['Richardson_change_Eh_Bohr']), abs(s0[k]['tight_minus_standard_Eh_Bohr']))) for k in DIRS},
          'grad_s1': {k: dict(Rf=s1[k]['S1_fine_Richardson_Eh_Bohr'],
                              res=max(abs(s1[k]['S1_fine_minus_coarse_Richardson_Eh_Bohr']), abs(s1[k]['S1_tighter_minus_standard_Eh_Bohr']))) for k in DIRS},
          'nac_01': {k: dict(Rf=nac[k]['fine_Richardson_per_Bohr'],
                             res=max(abs(nac[k]['Richardson_change_per_Bohr']), abs(nac[k]['tight_minus_standard_per_Bohr']))) for k in DIRS}}
    tight = {}
    with np.load(A / 'data/C16/S0/derivative.npz') as z:
        tight['grad_s0'] = (z['value'].copy(), 2.35e-9)
    with np.load(A / 'data/C16/S1/derivative.npz') as z:
        key = 'value' if 'value' in z.files else [k for k in z.files if z[k].shape == coords.shape][0]
        tight['grad_s1'] = (z[key].copy(), 2.28e-8)
    with np.load(A / 'data/C16/NAC/derivative.npz') as z:
        tight['nac_01'] = (z['value'].copy(), 9.8e-9)
    return q, coords, fd, tight


def main():
    q, coords, fd, tight = references()
    out = dict(cells={}, fd={k: v for k, v in fd.items()},
               tight_residuals={k: v[1] for k, v in tight.items()})
    rows = []
    for name, (d, qn) in CELLS.items():
        run = F.read_prod_run(PROD / d)
        tv, tr = tight[qn]
        its = []
        prev = None
        for it in run.get('iterates', []):
            v = it['value']
            if qn == 'nac_01':   # one global sign relative to the tight vector
                ph = 1.0 if np.linalg.norm(v - tv) <= np.linalg.norm(v + tv) else -1.0
                v = ph * v
                full = dict(L2=float(np.linalg.norm(v - tv)), max_abs=float(np.max(np.abs(v - tv))))
            else:
                full = dict(max_abs=float(np.max(np.abs(v - tv))), L2=float(np.linalg.norm(v - tv)))
            dirs = {}
            for k in DIRS:
                an = float(np.sum(v * q[k]))
                dirs[k] = dict(analytic=an, minus_Rf=an - fd[qn][k]['Rf'], fd_resolution=fd[qn][k]['res'])
            change = None if prev is None else float(np.max(np.abs(v - prev)))
            prev = v
            r = dict(cell=name, quantity=qn, iteration=it['iteration'], rho=it['r'],
                     wall_since_start_s=it['wall_since_start_s'], change_vs_previous=change,
                     full_max_abs_vs_tight=full['max_abs'], full_L2_vs_tight=full['L2'],
                     max_abs_directional_minus_Rf=max(abs(x['minus_Rf']) for x in dirs.values()),
                     **{f'{k}_minus_Rf': dirs[k]['minus_Rf'] for k in DIRS}, **{f'{k}_analytic': dirs[k]['analytic'] for k in DIRS})
            its.append(r)
            rows.append(r)
        stop = next((r for r in its if r['change_vs_previous'] is not None and r['change_vs_previous'] < 1e-6
                     and r['rho'] <= 1e-3), None)
        out['cells'][name] = dict(dir=str(PROD / d), quantity=qn, Mz=run.get('response_M'), stop_reason=run.get('stop_reason'),
                                  final_r=run.get('final_r'), total_wall_s=run.get('total_wall_s'), peak_rss_gib=run.get('peak_rss_gib'),
                                  threads=run.get('threads'), job=run.get('job'), host=run.get('host'),
                                  coords_max_diff=float(np.max(np.abs(run['coords_bohr'] - coords))) if 'coords_bohr' in run else None,
                                  iterates=its, derivative_change_stop=stop)
    (HERE / 'C16_PROD_COMPARISON.json').write_text(json.dumps(F.to_jsonable(out), indent=1) + '\n')
    with open(HERE / 'C16_PROD_COMPARISON.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    L = []
    for name, c in out['cells'].items():
        L.append(f"[{name}] M_z={c['Mz']} stop={c['stop_reason']} final rho={c['final_r']} wall={c['total_wall_s']:.0f}s "
                 f"peak={c['peak_rss_gib']:.2f}GiB threads={c['threads']} host={c['host']} job={c['job']} coords_diff={c['coords_max_diff']}")
        for r in c['iterates']:
            ch = '      --' if r['change_vs_previous'] is None else f"{r['change_vs_previous']:.1e}"
            L.append(f"   it {r['iteration']}: rho {r['rho']:.2e} t={r['wall_since_start_s'] / 60:6.1f} min  change {ch}  "
                     f"full max {r['full_max_abs_vs_tight']:.2e} L2 {r['full_L2_vs_tight']:.2e}  dir-Rf: "
                     f"{r['bla_minus_Rf']: .2e} {r['central_cc_minus_Rf']: .2e} {r['single_cc_minus_Rf']: .2e}")
        s = c['derivative_change_stop']
        L.append(f"   derivative-change stop -> iteration {None if s is None else s['iteration']} "
                 f"at {None if s is None else round(s['wall_since_start_s'] / 60, 1)} min")
    L.append('FD resolutions: ' + json.dumps({k: {d: round(v[d]['res'], 12) for d in DIRS} for k, v in fd.items()}))
    (HERE / 'C16_PROD_COMPARISON.txt').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
