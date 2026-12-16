#!/usr/bin/env python
"""C20H22 CAS(20,20): analytic S0/S1 NAC (and S0/S1 gradients) projected on q_BLA versus the BLA
finite differences of ten reoptimized SA-DMRG-CASSCF endpoints. Four standard and
four tight endpoints at h=0.001 and 0.0005 bohr are supplemented by a tight pair at 0.002 bohr.

NAC reference: phase-aligned overlap differences  D01(h) = [O~01(+h) - O~01(-h)] / 2h  with
O~[I,J] = <Psi_I(R0)|Psi_J'(R0 +- h q)>, displaced root J' matched to J and sign-fixed so that
O~[J,J] > 0 (active orbitals aligned by the polar factor inside pi_displace.py); the antisymmetrised
value (D01 - D10)/2 is used for C20H22. Richardson R_f = [4 D(0.0005) - D(0.001)] / 3 for each series.
Gradient reference: central energy differences of the same endpoints, and the archived C20 BLA ladder
(R_f S0 -0.019667670, S1 -0.407803378 Eh/a0).

Uses fdlib.py of jpca_v6 (read-only import). The direction q is taken from the endpoint files and is
checked against an independent construction from the SI definition of q_BLA.
Read-only on every input; writes C20_NAC_FD_COMPARISON.{json,csv,txt} under build/c20_nacfd.
Light (seconds, numpy only).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
V6 = Path('data')
import fdlib as F  # noqa: E402

HERE = Path('build/c20_nacfd')
HERE.mkdir(parents=True, exist_ok=True)
REF = Path('inputs/C20')
FD_DIR = V6 / 'runs/p1p2_20261211/P2_C20_nacfd/fd'
PROD = V6 / 'runs/prod_20261211'
RUNS = {  # cell: (directory, quantity, state index or None, M_z)
    'nac_Mz1024': (PROD / 'C20_NAC_Mz1024', 'nac_01', None, 1024),
    'nac_Mz512': (PROD / 'C20_NAC_Mz512', 'nac_01', None, 512),
    'grad_s0_Mz1024': (PROD / 'C20_S0_Mz1024', 'grad_s0', 0, 1024),
    'grad_s1_Mz1024': (PROD / 'C20_S1_Mz1024', 'grad_s1', 1, 1024),
    'grad_s1_Mz512': (PROD / 'C20_S1_Mz512', 'grad_s1', 1, 512),
}
ARCHIVED_RF = json.loads(Path('data/C20/BLA_RESOLUTION_RESULT.json').read_text())['Richardson_fine_Eh_Bohr']
ARCHIVED_RES = {0: 7.1e-9, 1: 7.2e-9}


def independent_bla(atoms, coords):
    """q_BLA from the SI definition: carbons ordered along the chain (here: by x after centring on the
    principal axis), +q stretches C=C (odd bonds b) and compresses C-C; translation removed; unit norm."""
    X = np.asarray(coords, float)
    c = [i for i, a in enumerate(atoms) if a.upper().startswith('C')]
    P = X[c] - X[c].mean(0)
    w, U = np.linalg.eigh(P.T @ P)
    axis = U[:, -1]
    order = [c[k] for k in np.argsort(P @ axis)]
    q = np.zeros_like(X)
    for b in range(len(order) - 1):
        i, j = order[b], order[b + 1]
        u = (X[j] - X[i]) / np.linalg.norm(X[j] - X[i])
        s = 1.0 if b % 2 == 0 else -1.0          # b = 1, 3, ... in 1-based counting = C=C bonds
        q[j] += s * u
        q[i] -= s * u
    q -= q.mean(0)
    return q / np.linalg.norm(q)


def main():
    with np.load(REF / 'reference.npz', allow_pickle=False) as z:
        atoms = [str(a) for a in z['atoms'].tolist()]
        coords = np.array(z['coords_bohr'])
    pts = F.fd_points(sorted(p for d in (FD_DIR, Path('data/summary/c20_nacfd/fd_extra')) for p in d.glob('bla_h*') if p.is_dir()))
    fd = F.fd_analysis(pts)
    q = next(p['q'] for p in pts if 'q' in p)
    q_ind = independent_bla(atoms, coords)
    q_sign = 1.0 if np.sum(q * q_ind) > 0 else -1.0
    out = dict(system='C20H22 STO-3G SA-3 CAS(20,20), M=256', reference=str(REF), fd_dir=str(FD_DIR),
               q_check=dict(max_abs_diff_vs_independent_SI_construction=float(np.max(np.abs(q - q_sign * q_ind))),
                            sign_relation=q_sign, norm=float(np.linalg.norm(q))),
               fd_endpoints=[{k: v for k, v in F.strip(p).items() if k not in ('O', 'perm', 'e', 'q', 'checks')}
                             for p in pts],
               fd=F.to_jsonable(F.strip(fd)), cells={})
    rows = []
    for name, (d, qn, st, mz) in RUNS.items():
        run = F.read_prod_run(d)
        rec = dict(dir=str(d), quantity=qn, Mz=mz, complete=run.get('complete'), stop_reason=run.get('stop_reason'),
                   final_r=run.get('final_r'), job=run.get('job'), total_wall_s=run.get('total_wall_s'),
                   peak_rss_gib=run.get('peak_rss_gib'), threads=run.get('threads'), iterates=[])
        for it in run.get('iterates', []):
            c = F.analytic_vs_fd(it['value'], q, fd, qn, st)
            ct = F.analytic_vs_fd(it['value'], q, fd, qn, st, key='best_tight') if fd.get('best_tight') else {}
            r = dict(cell=name, quantity=qn, Mz=mz, iteration=it['iteration'], rho=it['r'], analytic=c['analytic'],
                     fd_reference=c.get('fd_reference'), analytic_minus_fd=c.get('analytic_minus_fd'),
                     analytic_minus_fd_tight=ct.get('analytic_minus_fd'),
                     sign_relation=c.get('sign_relation'), fd_resolution=c.get('resolution'),
                     minus_central_std_0p001=(c.get('minus_central') or {}).get('std:0.001'),
                     minus_central_std_0p0005=(c.get('minus_central') or {}).get('std:0.0005'),
                     minus_central_tight_0p001=(c.get('minus_central') or {}).get('tight:0.001'),
                     minus_central_tight_0p0005=(c.get('minus_central') or {}).get('tight:0.0005'))
            if st is not None:
                r['analytic_minus_archived_Rf'] = c['analytic'] - ARCHIVED_RF[st]
            rec['iterates'].append(r)
            rows.append(r)
        if 'final_value' in run:
            v = run['final_value']
            rec['coords_max_diff_vs_reference'] = float(np.max(np.abs(run['coords_bohr'] - coords)))
            rec['norm'] = float(np.linalg.norm(v))
            rec['final'] = F.to_jsonable(F.strip(F.analytic_vs_fd(v, q, fd, qn, st)))
            if fd.get('best_tight'):
                rec['final_tight'] = F.to_jsonable(F.strip(F.analytic_vs_fd(v, q, fd, qn, st, key='best_tight')))
        out['cells'][name] = rec
    # NAC at two M_z: full-vector difference
    a, b = F.read_prod_run(RUNS['nac_Mz1024'][0]), F.read_prod_run(RUNS['nac_Mz512'][0])
    if 'final_value' in a and 'final_value' in b:
        out['nac_Mz1024_vs_Mz512'] = F.compare(a['final_value'], b['final_value'], 'nac_01')
    # gradients from the new endpoints versus the archived ladder (independent endpoint sets)
    best = fd.get('best') or {}
    if best.get('dE'):
        out['new_endpoints_vs_archived_ladder'] = {f'S{s}': dict(new_Rf=best['dE'][s], archived_Rf=ARCHIVED_RF[s],
                                                                  diff=best['dE'][s] - ARCHIVED_RF[s])
                                                   for s in (0, 1)}
    rt = fd.get('richardson_tight') or {}
    if len(rt) >= 2:   # tight series with three steps: truncation term |R_f - R_c|
        ks = sorted(rt, key=lambda k: rt[k]['h'])
        out['tight_series'] = dict(R_f=rt[ks[0]]['nac_antisym_0d1'], R_c=rt[ks[1]]['nac_antisym_0d1'],
                                   truncation=abs(rt[ks[0]]['nac_antisym_0d1'] - rt[ks[1]]['nac_antisym_0d1']),
                                   dE_R_f=rt[ks[0]]['dE'], dE_R_c=rt[ks[1]]['dE'])
    (HERE / 'C20_NAC_FD_COMPARISON.json').write_text(json.dumps(F.to_jsonable(out), indent=1) + '\n')
    with open(HERE / 'C20_NAC_FD_COMPARISON.csv', 'w', newline='') as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('cell', 'quantity', 'Mz', 'iteration', 'rho'), k))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    # text summary
    L = []
    L.append('C20H22 CAS(20,20) BLA: analytic vs finite differences (10 endpoints)')
    L.append(f"q check vs independent SI construction: max |dq| = {out['q_check']['max_abs_diff_vs_independent_SI_construction']:.2e}")
    for k, c in sorted((fd.get('central') or {}).items()):
        L.append(f"  central {k:13s} dE(S0,S1,S2) = {c['dE'][0]: .9f} {c['dE'][1]: .9f} {c['dE'][2]: .9f}   "
                 f"NAC01 antisym = {c['nac_antisym_0d1']: .9f}  sym part = {c['nac_symmetric_part']: .2e}  "
                 f"min matched overlap {c['min_matched_overlap']:.7f}")
    for k, r in (fd.get('richardson') or {}).items():
        L.append(f"  Richardson std {k}: dE = {r['dE'][0]: .9f} {r['dE'][1]: .9f}  NAC01 = {r['nac_antisym_0d1']: .9f}")
    for k, r in (fd.get('richardson_tight') or {}).items():
        L.append(f"  Richardson tight {k}: dE = {r['dE'][0]: .9f} {r['dE'][1]: .9f}  NAC01 = {r['nac_antisym_0d1']: .9f}")
    if best:
        L.append(f"  reference ({best['kind']} {best['pair']}): resolution {best.get('resolution')}")
        L.append(f"  extrapolation size R_f - D(0.0005): {best['terms'].get('richardson_minus_finest_central')}")
    for s, v in (out.get('new_endpoints_vs_archived_ladder') or {}).items():
        L.append(f"  {s} gradient: new-endpoint R_f {v['new_Rf']: .9f}, archived R_f {v['archived_Rf']: .9f}, diff {v['diff']: .2e}")
    for name, rec in out['cells'].items():
        L.append(f"[{name}] M_z={rec['Mz']} stop={rec['stop_reason']} final rho={rec['final_r']} wall={rec['total_wall_s']} s peak={rec['peak_rss_gib']} GiB")
        for r in rec['iterates']:
            extra = '' if r.get('analytic_minus_archived_Rf') is None else f"  vs archived R_f {r['analytic_minus_archived_Rf']: .2e}"
            L.append(f"   it {r['iteration']}: rho {r['rho']:.2e}  analytic {r['analytic']: .9f}  -FD(std R_f) {r['analytic_minus_fd']: .2e}"
                     f"  -FD(tight R_f) {r['analytic_minus_fd_tight'] if r['analytic_minus_fd_tight'] is None else format(r['analytic_minus_fd_tight'], ' .2e')}"
                     f"  -D(0.0005 std) {r['minus_central_std_0p0005']: .2e}{extra}")
    if out.get('nac_Mz1024_vs_Mz512'):
        L.append(f"NAC M_z 1024 vs 512 full vector: {out['nac_Mz1024_vs_Mz512']}")
    (HERE / 'C20_NAC_FD_COMPARISON.txt').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
