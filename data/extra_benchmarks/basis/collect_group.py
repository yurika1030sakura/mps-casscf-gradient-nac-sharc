"""Basis-set check: C8H10 pi CAS(8,8)/6-31G*, SA-3, reference M 128 (untruncated for this active space);
MPS responses at M_z 256: production (tol 1e-5) and tight (tol 1e-8, warm start from the production
solution) for grad E0, grad E1 and d01, compared as full Cartesian vectors with the FCI-based
SA-CASSCF reference (PySCF gradient/NAC modules, CSF term kept).  Read-only.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))

import xcollect as X  # noqa: E402

SYSTEMS = (('C8_631gd', 'C8H10 π CAS(8,8)/6-31G*'),)


def collect(group_dir):
    group_dir = Path(group_dir)
    lines = ['## Basis-set check: C8H10 π CAS(8,8)/6-31G*, SA-3, vs FCI-based SA-CASSCF', '',
             'All-trans C8H10 (same construction as the STO-3G polyenes), π active space selected by reflection '
             'parity in the 6-31G* basis, three singlet roots with equal weights, reference M = 128 (no truncation '
             'for CAS(8,8)). MPS responses at M_z = 256: production run to ρ ≤ 1e-5 (at most 10 iterations) and a '
             'tight run to 1e-8 (at most 12 iterations, stall rule, warm start from the production solution).', '']
    data = {}
    for sysname, title in SYSTEMS:
        d = group_dir / sysname
        ref, fci = X.ref_summary(d / 'ref'), X.fci_summary(d / 'fci')
        res = fci.get('ci_eigen_residuals')
        e_ref, e_fci = ref.get('e_states'), fci.get('e_states')
        de = [a - b for a, b in zip(e_ref, e_fci)] if e_ref and e_fci and len(e_ref) == len(e_fci) else None
        lines += [f'### {title}', '',
                  f"Reference: {ref.get('status')}, basis {ref.get('basis')}, M = {ref.get('state_m')}, orbital "
                  f"gradient {X.g(ref.get('orbital_gradient_norm'))}. FCI: {fci.get('status')}, "
                  f"{fci.get('n_determinants') or '–'} determinants, CASSCF qualified = {fci.get('casscf_qualified')}, "
                  f"orbital gradient {X.g(fci.get('orbital_gradient_norm'))}, largest CI eigen-residual "
                  f"{X.g(max(res) if res else None)} Eh, CG converged = {fci.get('cg_converged')}.", '',
                  'E(DMRG) − E(FCI-based SA-CASSCF) per state (Eh): '
                  + (', '.join(X.g(x) for x in de) if de else 'pending'), '',
                  '| quantity | production: first ρ ≤ 1e-5 | production end point | tight end point | '
                  'tight rel. L2 | wall prod / tight (min) | status |', '|---|---|---|---|---|---|---|']
        cells = {}
        for q in X.QUANT:
            fv = X.fci_value(d / 'fci', q)
            p = X.response(d / f'dmrg_{q}', fv, q)
            t = X.response(d / f'dmrg_{q}_tight', fv, q)
            cells[q] = dict(production=p, tight=t)
            pf, tf = p.get('final') or {}, t.get('final') or {}
            wall = '/'.join(X.g((r.get('wall_s') or 0) / 60, '.1f') if r.get('wall_s') else '–' for r in (p, t))
            lines.append(f"| {X.LABEL[q]} | {X.err_cell(p, 'production')} | {X.g(pf.get('error'))} "
                         f"(ρ {X.g(p.get('final_rho'), '.1e')}, {p.get('stop_reason') or '–'}) | {X.g(tf.get('error'))} "
                         f"(ρ {X.g(t.get('final_rho'), '.1e')}, {t.get('stop_reason') or '–'}) | {X.g(tf.get('rel_L2'))} | "
                         f"{wall} | {p.get('status')}/{t.get('status')} |")
        lines += ['']
        data[sysname] = dict(ref=ref, fci=fci, e_dmrg_minus_fci=de,
                             series={f'{q}_{k}': [dict(iteration=s['iteration'], rho=s['rho'], error=s['error'],
                                                       rel_L2=s['rel_L2']) for s in r.get('series', [])]
                                     for q, v in cells.items() for k, r in v.items()},
                             cells={q: {k: X.strip_series(r) for k, r in v.items()} for q, v in cells.items()})
    return dict(group='basis', title='Basis-set check', markdown='\n'.join(lines), data=data)
