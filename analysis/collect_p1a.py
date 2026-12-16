#!/usr/bin/env python
"""P1a collector: C12 (state M) x (response M_z) ladder vs FCI-based SA-CASSCF, plus the finite-M
energy derivative (FD of the finite-M SA-DMRG-CASSCF energies along BLA at one M).

Reads (never modifies) the ladder cells, the external cells of the concurrent FCI-benchmark workflow
(M = 256, M_z = 1024; tol 1e-8 'tight' and tol 1e-5 'prod'), the FCI arrays and the FD endpoints.
Writes, in --out:
  P1A_LADDER.json  every cell: stop reason, residual, cost, full-vector error vs FCI (gradients: max|.|
                   and L2; NAC: global-phase-aligned L2/max), BLA projections, error of every iterate;
                   reference energies minus FCI per M; FD block (below)
  P1A_LADDER.csv   one row per cell (final derivative);  P1A_ITERATES.csv  one row per iterate
  P1A_FD.json      FD of E_I(M) along BLA (central differences, Richardson, resolution, overlap NAC)
                   and, per quantity, finite-M FD  vs  analytic g(M, M_z).q  vs  FCI g.q
usage: collect_p1a.py --spec P1a_C12/P1A_SPEC.json --out P1a_C12
Safe to run at any time (missing pieces are reported as missing).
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

QUANT = ('grad_s0', 'grad_s1', 'nac_01')
STATE_OF = {'grad_s0': 0, 'grad_s1': 1, 'nac_01': None}


def load_fci(spec):
    f = spec['fci']
    out = dict(source=f)
    for qn in QUANT:
        p = Path(f.get(qn, ''))
        if f.get(qn) and p.exists():
            with np.load(p, allow_pickle=False) as z:
                out[qn] = np.array(z['value'])
                out['coords'] = np.array(z['coords_bohr'])
                if 'e_states' in z.files:
                    out['e_states'] = np.array(z['e_states'])
                out.setdefault('atoms', [str(x) for x in z['atoms'].tolist()])
    r = F.jload(f.get('result', ''))
    if r:
        cas = (r.get('stages') or {}).get('casscf') or {}
        out['result_summary'] = dict(complete=r.get('complete'), fci_e_states=r.get('fci_e_states'),
                                     n_determinants=r.get('n_determinants'), orbital_gradient_norm=cas.get('orbital_gradient_norm'),
                                     e_dmrg_minus_fci=cas.get('e_dmrg_minus_fci'))
        out['stage_costs'] = {k: {kk: v.get(kk) for kk in ['wall_s', 'cpu_s', 'peak_rss_gib', 'cg_iterations', 'cg_converged']}
                              for k, v in (r.get('stages') or {}).items() if isinstance(v, dict)}
    return out


def qty_of(name):
    return 'nac_01' if name.startswith('nac') else ('grad_s1' if name.startswith('grad_s1') else 'grad_s0')


def err_key(qn):
    return 'L2_error' if qn == 'nac_01' else 'max_abs_error'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--spec', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    spec = json.loads(a.spec.read_text())
    fci = load_fci(spec)
    cells = []
    for M, row in spec['rows'].items():
        for name, d in row['cells'].items():
            cells.append(dict(M=int(M), Mz=int(name.rsplit('_Mz', 1)[1]), quantity=qty_of(name), source='p1a',
                              tol=spec.get('tolerance'), reference=row['reference'], run=F.read_prod_run(d)))
    for ext in spec.get('external_cells', []):
        cells.append(dict(M=int(ext['M']), Mz=int(ext['Mz']), quantity=ext['quantity'], source=ext.get('note', 'external'),
                          tol=ext.get('tol'), reference=ext.get('reference'), run=F.read_prod_run(ext['dir'])))
    # BLA direction from the FCI geometry (all references share polyene_geometry(n))
    atoms, coords = fci.get('atoms'), fci.get('coords')
    if coords is None:
        for c in cells:
            if 'coords_bohr' in c['run']:
                atoms, coords = c['run']['atoms'], c['run']['coords_bohr']
                break
    q = None
    if coords is not None:
        q = F.bla_direction(atoms, coords)
    rows, itrows = [], []
    for c in cells:
        run, qn = c['run'], c['quantity']
        tgt = fci.get(qn)
        out = dict(M=c['M'], Mz=c['Mz'], ratio_Mz_over_M=c['Mz'] / c['M'], quantity=qn, source=c['source'], tol=c['tol'],
                   exists=run.get('exists'), complete=run.get('complete'), stop_reason=run.get('stop_reason'),
                   stall=run.get('stall'), final_r=run.get('final_r'), iterations=run.get('iterations_last_attempt'),
                   attempts=len(run.get('attempts', [])), total_wall_s=run.get('total_wall_s'),
                   solve_wall_s=run.get('solve_wall_s'), assembly_wall_s=run.get('assembly_wall_s'),
                   peak_rss_gib=run.get('peak_rss_gib'), threads=run.get('threads'), job=run.get('job'),
                   max_response_bond_dim=max([b for b in run.get('response_bond_dims', []) if b] or [0]) or None,
                   error=run.get('error'), dir=run.get('dir'))
        if 'final_value' in run:
            v = run['final_value']
            out['norm'] = float(np.linalg.norm(v))
            if fci.get('coords') is not None:
                out['coords_max_diff_vs_FCI'] = float(np.max(np.abs(run['coords_bohr'] - fci['coords'])))
            if q is not None:
                out['bla_projection'] = float(np.sum(v * q))
            if tgt is not None:
                out['vs_FCI'] = F.compare(v, tgt, qn)
                out['error'] = out['vs_FCI'][err_key(qn)]
                if q is not None:
                    tq = float(np.sum(tgt * q))
                    ph = out['vs_FCI'].get('phase', 1)
                    out['FCI_bla_projection'] = tq
                    out['bla_error_vs_FCI'] = float(np.sum(v * q) - ph * tq)
        its = []
        for it in run.get('iterates', []):
            row = dict(M=c['M'], Mz=c['Mz'], quantity=qn, source=c['source'], tol=c['tol'], attempt=it['attempt'],
                       iteration=it['iteration'], r=it['r'], wall_since_start_s=it['wall_since_start_s'])
            if tgt is not None:
                cmp_ = F.compare(it['value'], tgt, qn)
                row.update(err_max_abs=cmp_.get('max_abs_error'), err_L2=cmp_.get('L2_error'))
            if q is not None:
                row['bla_projection'] = float(np.sum(it['value'] * q))
            its.append(row)
            itrows.append(row)
        out['iterates'] = its
        out['per_iteration'] = run.get('per_iteration')
        rows.append(out)
    # reference energies vs FCI (finite-M energy error)
    energies = {}
    refs = {M: row['reference'] for M, row in spec['rows'].items()}
    for M, ref in refs.items():
        r = F.jload(Path(ref) / 'result.json') or {}
        b = r.get('build') or {}
        e = b.get('e_states')
        energies[M] = dict(reference=ref, e_states=e, wall_s=r.get('wall_s'), max_rss_KiB=r.get('max_rss_KiB'),
                           orbital_tol=(r.get('arguments') or {}).get('orbital_tol'),
                           orbital_gradient_norm=b.get('orbital_gradient_norm'), failed_builds=r.get('failed_builds'),
                           threads=(r.get('arguments') or {}).get('threads'))
        if e is not None and fci.get('e_states') is not None:
            energies[M]['minus_FCI_Eh'] = (np.asarray(e) - fci['e_states']).tolist()
    # FD at the finite-M bond dimension(s): spec['fd'] is a list (older specs: one dict)
    fd_blocks = spec.get('fd') or []
    if isinstance(fd_blocks, dict):
        fd_blocks = [fd_blocks]
    fds = []
    for blk in fd_blocks:
        fdd = Path(blk['dir'])
        pts = F.fd_points(sorted(p for p in fdd.glob('bla_h*') if p.is_dir()))
        ana = F.fd_analysis(pts)
        fd = dict(M=blk['M'], reference=blk['reference'], protocol=blk.get('protocol'),
                  endpoints=[F.strip({k: v for k, v in p.items() if k not in ('O', 'perm', 'e', 'q')}) for p in pts],
                  analysis=ana)
        qfd = next((p['q'] for p in pts if 'q' in p), None)
        if qfd is not None and q is not None:
            fd['q_consistency_max_abs'] = float(np.max(np.abs(qfd - q)))
        if ana.get('best') and q is not None:
            Mfd = int(blk['M'])
            comp = []
            for r in rows:
                if r['M'] != Mfd or 'bla_projection' not in r:
                    continue
                c = F.analytic_vs_fd(np.array([0.0]), np.array([0.0]), ana, r['quantity'], STATE_OF[r['quantity']])
                a_ = r['bla_projection']
                fdv = c.get('fd_reference')
                if r['quantity'] == 'nac_01':
                    ph = 1 if abs(a_ - fdv) <= abs(a_ + fdv) else -1
                    fdv = ph * fdv
                rec = dict(M=Mfd, Mz=r['Mz'], quantity=r['quantity'], tol=r['tol'], analytic_bla=a_, finite_M_FD=fdv,
                           fd_kind=c.get('fd_kind'), fd_resolution=c.get('resolution'),
                           analytic_minus_finite_M_FD=a_ - fdv, final_r=r['final_r'], stop_reason=r['stop_reason'])
                if 'FCI_bla_projection' in r:
                    ph2 = (r.get('vs_FCI') or {}).get('phase', 1)
                    tq = ph2 * r['FCI_bla_projection']
                    rec.update(FCI_bla=tq, analytic_minus_FCI=a_ - tq, finite_M_FD_minus_FCI=fdv - tq)
                comp.append(rec)
            fd['analytic_vs_finite_M_FD'] = sorted(comp, key=lambda x: (x['quantity'], x['Mz']))
        fds.append(fd)
    res = dict(spec=str(a.spec), system=spec.get('system'), fci_available=sorted(k for k in QUANT if k in fci),
               fci_meta={k: fci.get(k) for k in ('source', 'result_summary', 'stage_costs')},
               reference_energies=energies, cells=[F.strip(r) for r in rows],
               bla_direction='engine named_directions bla (unit vector, Bohr)' if q is not None else None,
               fd=[F.strip(f) for f in fds])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'P1A_LADDER.json').write_text(json.dumps(F.to_jsonable(res), indent=1) + '\n')
    if fds:
        (a.out / 'P1A_FD.json').write_text(json.dumps(F.to_jsonable([F.strip(f) for f in fds]), indent=1) + '\n')
    cols = ['M', 'Mz', 'ratio_Mz_over_M', 'quantity', 'source', 'tol', 'complete', 'stop_reason', 'final_r', 'iterations',
            'attempts', 'solve_wall_s', 'total_wall_s', 'peak_rss_gib', 'threads', 'max_response_bond_dim',
            'err_max_abs', 'err_L2', 'bla_projection', 'FCI_bla_projection', 'bla_error_vs_FCI', 'job']
    with open(a.out / 'P1A_LADDER.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            v = dict(r)
            v['err_max_abs'] = (r.get('vs_FCI') or {}).get('max_abs_error')
            v['err_L2'] = (r.get('vs_FCI') or {}).get('L2_error')
            w.writerow(v)
    with open(a.out / 'P1A_ITERATES.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['M', 'Mz', 'quantity', 'source', 'tol', 'attempt', 'iteration', 'r',
                                          'wall_since_start_s', 'err_max_abs', 'err_L2', 'bla_projection'],
                           extrasaction='ignore')
        w.writeheader()
        w.writerows(itrows)
    n_done = sum(1 for r in rows if r.get('complete'))
    print(f'cells: {len(rows)} ({n_done} complete); FCI: {res["fci_available"]}; FD at M = '
          f'{[f["M"] for f in fds if f["analysis"].get("best")]}')
    for M, e in energies.items():
        print(f"  M={M}: E-E_FCI={e.get('minus_FCI_Eh')} orbtol={e.get('orbital_tol')} |g_orb|={e.get('orbital_gradient_norm')}")
    for r in sorted(rows, key=lambda x: (x['quantity'], x['M'], x['Mz'], str(x['tol']))):
        e = r.get('vs_FCI') or {}
        print(f"  {r['quantity']:8s} M={r['M']:4d} Mz={r['Mz']:5d} tol={r['tol']} stop={r['stop_reason']} r={r['final_r']} "
              f"err_max={e.get('max_abs_error')} err_L2={e.get('L2_error')} bla_err={r.get('bla_error_vs_FCI')}")
    for fd in fds:
        if not fd.get('analytic_vs_finite_M_FD'):
            continue
        best = fd['analysis']['best']
        print(f"  FD (M={fd['M']}): {best['kind']} {best['pair']} dE={best['dE']} nac={best['nac_antisym_0d1']} "
              f"resolution={best.get('resolution', {}).get('dE')}, {best.get('resolution', {}).get('nac')}")
        for c in fd['analytic_vs_finite_M_FD']:
            print('   ', {k: c.get(k) for k in ('quantity', 'Mz', 'analytic_minus_finite_M_FD', 'analytic_minus_FCI',
                                                 'finite_M_FD_minus_FCI', 'fd_resolution')})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
