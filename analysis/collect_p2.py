#!/usr/bin/env python
"""P2 collector (beyond exact CI: C24, C30; also the C4 smoke): analytic S0/S1 gradients and the S0/S1
NAC (prod_driver_p1, M_z 512 at tol 1e-5, S0 also at M_z 1024) against the BLA finite-difference
ladder (independently re-optimised SA-DMRG-CASSCF endpoints: std pairs at h and 2h -> central
differences + Richardson R_f; tight pair at h -> endpoint-convergence resolution; NAC by phase-aligned
overlap differences), plus timing / memory of every derivative, iterate and endpoint, and the cost of
the SA-DMRG-CASSCF reference itself.

usage: collect_p2.py --spec <base>/P2_SPEC.json            (writes <base>/P2_<label>_RESULT.{json,csv},
                                                             <base>/P2_<label>_ITERATES.csv)
Read-only on inputs; safe to run at any time (missing pieces are reported as missing).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import fdlib as F  # noqa: E402

STATE_OF = {'grad_s0': 0, 'grad_s1': 1, 'nac_01': None}


def reference_cost(ref):
    r = F.jload(Path(ref) / 'result.json') or {}
    b = r.get('build') or {}
    args = r.get('arguments') or {}
    return dict(wall_s=r.get('wall_s'), build_wall_s=b.get('wall_s'), max_rss_gib=(r.get('max_rss_KiB') or 0) / 1024 ** 2 or None,
                threads=args.get('threads'), state_m=args.get('state_m'), orbital_tol=args.get('orbital_tol'),
                orbital_gradient_norm=b.get('orbital_gradient_norm'), e_states=b.get('e_states'),
                engine_commit=r.get('commit') or (r.get('engine') or {}).get('commit'), job=r.get('job'),
                note='SA-DMRG-CASSCF reference build from the default (RHF/localized) guess, not from a nearby geometry')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--spec', type=Path, required=True)
    a = ap.parse_args()
    spec = json.loads(a.spec.read_text())
    base, ref, label = Path(spec['base']), Path(spec['reference']), spec['label']
    with np.load(ref / 'reference.npz', allow_pickle=False) as z:
        atoms = [str(x) for x in z['atoms'].tolist()]
        coords = np.array(z['coords_bohr'])
        e_ref = np.array(z['e_states'])
    q = F.bla_direction(atoms, coords)
    fd_dirs = sorted(p for p in Path(spec['fd_dir']).glob('bla_h*') if p.is_dir())
    pts = F.fd_points(fd_dirs)
    fd = F.fd_analysis(pts)
    qfd = next((p['q'] for p in pts if 'q' in p), None)
    out = dict(label=label, system=spec.get('system'), reference=str(ref), reference_e_states=e_ref.tolist(),
               reference_cost=reference_cost(ref), bla_direction='engine named_directions bla (unit vector, Bohr)',
               q_consistency_max_abs=None if qfd is None else float(np.max(np.abs(qfd - q))),
               fd_protocol=spec.get('fd_protocol'),
               fd_endpoints=[F.strip({k: v for k, v in p.items() if k not in ('O', 'perm', 'e', 'q')}) for p in pts],
               fd=fd, cells={})
    rows, itrows = [], []
    values = {}
    for name, cell in spec['cells'].items():
        qn, mz = cell['quantity'], int(cell['Mz'])
        run = F.read_prod_run(cell['dir'])
        rec = {k: run.get(k) for k in ['exists', 'complete', 'stop_reason', 'stall', 'final_r', 'iterations_last_attempt',
                                       'total_wall_s', 'solve_wall_s', 'assembly_wall_s', 'reference_restore_s',
                                       'checkpoint_io_s', 'peak_rss_gib', 'effective_cores', 'threads', 'job', 'host',
                                       'error', 'response_bond_dims', 'attempts', 'per_iteration']}
        rec.update(quantity=qn, Mz=mz, tol=cell.get('tol'))
        if rec.get('total_wall_s') and rec.get('threads'):
            rec['core_hours'] = rec['total_wall_s'] * rec['threads'] / 3600
        its = []
        for it in run.get('iterates', []):
            row = dict(cell=name, quantity=qn, Mz=mz, attempt=it['attempt'], iteration=it['iteration'], r=it['r'],
                       wall_since_start_s=it['wall_since_start_s'], assembly_wall_s=it.get('assembly_wall_s'))
            cmp_ = F.analytic_vs_fd(it['value'], q, fd, qn, STATE_OF[qn])
            row.update(bla=cmp_['analytic'], analytic_minus_fd=cmp_.get('analytic_minus_fd'))
            if fd.get('best_tight'):
                row['analytic_minus_fd_tight'] = F.analytic_vs_fd(it['value'], q, fd, qn, STATE_OF[qn],
                                                                  key='best_tight').get('analytic_minus_fd')
            its.append(row)
            itrows.append(row)
        rec['iterates'] = its
        if 'final_value' in run:
            v = run['final_value']
            values[name] = (qn, v)
            rec['norm'] = float(np.linalg.norm(v))
            rec['translation_sum_max_abs'] = float(np.max(np.abs(v.sum(axis=0))))
            rec['coords_max_diff_vs_reference'] = float(np.max(np.abs(run['coords_bohr'] - coords)))
            rec['vs_fd'] = F.analytic_vs_fd(v, q, fd, qn, STATE_OF[qn])
            if fd.get('best_tight'):
                rec['vs_fd_tight'] = F.analytic_vs_fd(v, q, fd, qn, STATE_OF[qn], key='best_tight')
        out['cells'][name] = rec
        vf = rec.get('vs_fd') or {}
        rows.append(dict(cell=name, quantity=qn, Mz=mz, complete=rec.get('complete'), stop_reason=rec.get('stop_reason'),
                         final_r=rec.get('final_r'), iterations=rec.get('iterations_last_attempt'),
                         attempts=len(rec.get('attempts') or []), bla_analytic=vf.get('analytic'),
                         bla_fd=vf.get('fd_reference'), fd_kind=vf.get('fd_kind'),
                         analytic_minus_fd=vf.get('analytic_minus_fd'), fd_resolution=vf.get('resolution'),
                         analytic_minus_fd_tight=(rec.get('vs_fd_tight') or {}).get('analytic_minus_fd'),
                         total_wall_s=rec.get('total_wall_s'), solve_wall_s=rec.get('solve_wall_s'),
                         assembly_wall_s=rec.get('assembly_wall_s'), peak_rss_gib=rec.get('peak_rss_gib'),
                         threads=rec.get('threads'), core_hours=rec.get('core_hours'), job=rec.get('job')))
    # same quantity at two M_z: full-vector difference (e.g. S0 at M_z 512 vs 1024)
    cross = []
    names = sorted(values)
    for i, n1 in enumerate(names):
        for n2 in names[i + 1:]:
            if values[n1][0] == values[n2][0]:
                c = F.compare(values[n1][1], values[n2][1], values[n1][0])
                cross.append(dict(a=n1, b=n2, **c))
    out['cross_Mz'] = cross
    ends = [p for p in pts if not p.get('missing')]
    out['fd_cost'] = dict(n_endpoints=len(pts), n_passed=sum(1 for p in ends if p.get('passed')),
                          endpoint_wall_s={Path(p['dir']).name: p.get('wall_s') for p in ends},
                          endpoint_peak_rss_gib={Path(p['dir']).name: p.get('peak_rss_gib') for p in ends})
    base.mkdir(parents=True, exist_ok=True)
    (base / f'P2_{label}_RESULT.json').write_text(json.dumps(F.to_jsonable(F.strip(out)), indent=1) + '\n')
    if rows:
        with open(base / f'P2_{label}_RESULT.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    with open(base / f'P2_{label}_ITERATES.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['cell', 'quantity', 'Mz', 'attempt', 'iteration', 'r', 'wall_since_start_s',
                                          'assembly_wall_s', 'bla', 'analytic_minus_fd', 'analytic_minus_fd_tight'],
                           extrasaction='ignore')
        w.writeheader()
        w.writerows(itrows)
    best = fd.get('best') or {}
    print(f"{label}: FD endpoints {out['fd_cost']['n_passed']}/{len(pts)} passed; FD reference {best.get('kind')} "
          f"{best.get('pair')}; resolution {best.get('resolution')}")
    print('  FD dE:', best.get('dE'), ' NAC_01:', best.get('nac_antisym_0d1'))
    for r in rows:
        print(f"  {r['cell']:18s} stop={r['stop_reason']} r={r['final_r']} it={r['iterations']} "
              f"g.q={r['bla_analytic']} FD={r['bla_fd']} diff={r['analytic_minus_fd']} diff_tight={r['analytic_minus_fd_tight']} res={r['fd_resolution']} "
              f"wall={r['total_wall_s']} peak={r['peak_rss_gib']}")
    for c in cross:
        print('  cross-Mz', c)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
