#!/usr/bin/env python
"""Compare assembled analytic derivatives with the archived finite-difference references.

modes
  c20_s0 : C20 S0 gradient . q_BLA vs BLA fine-Richardson FD (push_20261014/c20)
  c20_s1 : C20 S1 gradient . q_BLA vs the S1 entry of the same BLA ladder (12-11)
  c16_s0 : C16 S0 gradient . q (bla, central_cc, single_cc) vs the v5 24-point FD
           (candidate_v5/c16_gradient_summary.json); also full-vector difference to the
           v5 converged M3072 analytic gradient (r = 2.35e-9)
  c16_s1 : C16 S1 gradient . q vs the S1 FD from the same 24 endpoints
           (data/C16/S1/fd.json)

Inputs are run directories of assemble_saved.py (<dir>/<label>/derivative.{npz,json})
and/or prod_driver.py (<dir>/derivatives/iter_*.{npz,json}, <dir>/derivative.{npz,json}).
Every record is reported; nothing is filtered by residual.
FD acceptance (pre-declared, proposed_acceptance_protocol): |g.q - FD| <= max(1e-6 Eh/Bohr, 3 x FD resolution),
with FD resolution = max(|fine - coarse Richardson|, |tight - standard|).
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

A = Path('.')
ROOT = A


def fd_reference(mode):
    if mode in ('c20_s0', 'c20_s1'):
        root = 0 if mode == 'c20_s0' else 1  # per-root arrays [S0, S1, S2] of the archived BLA ladder
        res = json.loads((A / 'data/C20/BLA_RESOLUTION_RESULT.json').read_text())
        with np.load(ROOT / 'inputs/C20/directions.npz') as z:
            q = {'bla': z['bla'].copy()}
            coords = z['coords_bohr'].copy()
        fd = {'bla': dict(FD=res['Richardson_fine_Eh_Bohr'][root],
                          fine_minus_coarse=res['Richardson_fine_minus_coarse_Eh_Bohr'][root],
                          tight_minus_standard=res['tight_minus_standard_Eh_Bohr'][root])}
        src = [str(A / 'data/C20/BLA_RESOLUTION_RESULT.json'), str(A / 'data/C20/BLA_LADDER_RESULT.json')]
        return q, coords, fd, None, src
    with np.load(ROOT / 'inputs/C16/directions.npz') as z:
        q = {k: z[k].copy() for k in ('bla', 'central_cc', 'single_cc')}
        coords = z['coords_bohr'].copy()
    if mode == 'c16_s0':
        p = A / 'data/C16/S0/fd.json'
        s = json.loads(p.read_text())['directions']
        fd = {k: dict(FD=s[k]['fine_Richardson_Eh_Bohr'], fine_minus_coarse=s[k]['Richardson_change_Eh_Bohr'],
                      tight_minus_standard=s[k]['tight_minus_standard_Eh_Bohr']) for k in q}
        with np.load(ROOT / 'data/C16/S0/derivative.npz') as z:
            full = z['value'].copy()
        return q, coords, fd, full, [str(p), str(ROOT / 'data/C16/S0/derivative.npz')]
    if mode == 'c16_s1':
        p = A / 'data/C16/S1/fd.json'
        s = json.loads(p.read_text())['directions']
        fd = {k: dict(FD=s[k]['S1_fine_Richardson_Eh_Bohr'], fine_minus_coarse=s[k]['S1_fine_minus_coarse_Richardson_Eh_Bohr'],
                      tight_minus_standard=s[k]['S1_tighter_minus_standard_Eh_Bohr']) for k in q}
        return q, coords, fd, None, [str(p)]
    raise ValueError(mode)


def records(dirs):
    for d in dirs:
        d = Path(d)
        for js in sorted(d.rglob('*.json')):
            npz = js.with_suffix('.npz')
            if not npz.exists():
                continue
            try:
                rec = json.loads(js.read_text())
            except Exception:
                continue
            if 'derivative' in rec and isinstance(rec['derivative'], dict):  # assemble_saved
                res = rec.get('residual') or {}
                yield dict(kind='assemble_saved', run=str(d), label=rec.get('label'), npz=str(npz),
                           source=rec.get('source'),
                           r_recomputed=res.get('true_residual_relative'),
                           r_stored=(rec.get('input') or {}).get('stored_relative_residual'),
                           zero_vector=rec.get('zero_vector'))
            elif 'iteration' in rec and 'sha256' in rec:  # prod_driver
                yield dict(kind='prod_driver' + ('_final' if js.name == 'derivative.json' else '_iter'),
                           run=str(d), label=js.stem, npz=str(npz), iteration=rec.get('iteration'),
                           r_recomputed=rec.get('true_residual_relative'), r_stored=None,
                           wall_since_start_s=rec.get('wall_since_start_s'), response_M=rec.get('response_M'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['c20_s0', 'c20_s1', 'c16_s0', 'c16_s1'], required=True)
    p.add_argument('--out', required=True, type=Path, help='output stem (writes .json and .csv)')
    p.add_argument('dirs', nargs='+')
    a = p.parse_args()
    q, coords, fd, full, src = fd_reference(a.mode)
    rows = list(records(a.dirs))
    vals = {}
    for r in rows:
        with np.load(r['npz'], allow_pickle=False) as z:
            g = z['value'].copy()
            c = z['coords_bohr'].copy()
        r['coords_max_diff_vs_FD'] = float(np.max(np.abs(c - coords)))
        vals[r['npz']] = g
        r['directions'] = {}
        worst = 0.0
        ok = True
        for k, v in q.items():
            an = float(np.sum(g * v))
            f = fd[k]
            resol = max(abs(f['fine_minus_coarse']), abs(f['tight_minus_standard']))
            err = an - f['FD']
            lim = max(1e-6, 3 * resol)
            r['directions'][k] = dict(analytic=an, FD_fine_Richardson=f['FD'], analytic_minus_FD=err,
                                      FD_resolution=resol, acceptance_limit=lim, within_limit=abs(err) <= lim)
            worst = max(worst, abs(err))
            ok = ok and abs(err) <= lim
        r['max_abs_directional_error'] = worst
        r['within_FD_acceptance'] = ok
        if full is not None:
            r['max_abs_diff_vs_v5_converged_gradient'] = float(np.max(np.abs(g - full)))
    # full-vector change relative to the lowest-residual record in this set
    finite = [r for r in rows if isinstance(r.get('r_recomputed'), (int, float)) and r['r_recomputed'] is not None
              and math.isfinite(r['r_recomputed']) and not r.get('zero_vector')]
    if finite:
        best = min(finite, key=lambda r: r['r_recomputed'])
        gb = vals[best['npz']]
        for r in rows:
            r['max_abs_diff_vs_lowest_residual_record'] = float(np.max(np.abs(vals[r['npz']] - gb)))
        lowest = dict(npz=best['npz'], r=best['r_recomputed'])
    else:
        lowest = None
    rows.sort(key=lambda r: (-(r['r_recomputed'] if isinstance(r.get('r_recomputed'), (int, float)) else
                               (r['r_stored'] or 2.0))))
    out = dict(mode=a.mode, FD_sources=src, FD=fd, lowest_residual_reference=lowest, n=len(rows), rows=rows,
               acceptance='|g.q - FD| <= max(1e-6 Eh/Bohr, 3 x FD resolution)')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    Path(str(a.out) + '.json').write_text(json.dumps(out, indent=1) + '\n')
    keys = list(q)
    with open(str(a.out) + '.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['kind', 'label', 'iteration', 'r_recomputed', 'r_stored'] +
                   [f'{k}_analytic_minus_FD' for k in keys] +
                   ['max_abs_directional_error', 'within_FD_acceptance', 'max_abs_diff_vs_lowest_r',
                    'max_abs_diff_vs_v5', 'npz'])
        for r in rows:
            w.writerow([r['kind'], r['label'], r.get('iteration'), r.get('r_recomputed'), r.get('r_stored')] +
                       [r['directions'][k]['analytic_minus_FD'] for k in keys] +
                       [r['max_abs_directional_error'], r['within_FD_acceptance'],
                        r.get('max_abs_diff_vs_lowest_residual_record'),
                        r.get('max_abs_diff_vs_v5_converged_gradient'), r['npz']])
    for r in rows:
        print(f"{r['kind']:18s} {str(r['label'])[:40]:40s} r={r.get('r_recomputed')!s:24s} stored={r.get('r_stored')!s:24s} "
              f"max|dir err|={r['max_abs_directional_error']:.3e} ok={r['within_FD_acceptance']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
