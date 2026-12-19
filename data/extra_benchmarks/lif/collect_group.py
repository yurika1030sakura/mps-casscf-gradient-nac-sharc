"""LiF avoided-crossing group: MPS response derivatives vs FCI-based SA-CASSCF along the Li-F scan.

Reads GRID.json and, per point, ref/, fci/ and the three response steps (grad_s0, nac_01, grad_s1,
every stored FGMRES iterate).  Returns the RESULTS.md section and the figure data (energies, gap,
|d01|, final / production errors, and the full error-vs-rho series per point).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import numpy as np  # noqa: E402

import xcollect as X  # noqa: E402


def collect(group_dir):
    group_dir = Path(group_dir)
    grid = json.loads((group_dir / 'GRID.json').read_text())
    pts = sorted(grid['points'], key=lambda p: p['R_angstrom'])
    rows, data_pts = [], []
    for p in pts:
        pd = Path(p['dir'])
        ref, fci = X.ref_summary(pd / 'ref'), X.fci_summary(pd / 'fci')
        resp = {q: X.response(pd / q, X.fci_value(pd / 'fci', q), q) for q in X.QUANT}
        e = fci.get('e_states') or ref.get('e_states')
        gap = (e[1] - e[0]) if e and len(e) > 1 else None
        nac_ref = X.fci_value(pd / 'fci', 'nac_01')
        rec = dict(R_angstrom=p['R_angstrom'], task=p['task'], gap_Eh=gap, e_states=e, ref=ref, fci=fci,
                   nac_norm_fci=None if nac_ref is None else float(np.linalg.norm(nac_ref)),
                   e_dmrg_minus_fci=fci.get('e_dmrg_minus_fci'), responses=resp)
        data_pts.append(rec)
        status = 'done' if all(r.get('status') == 'complete' for r in resp.values()) and fci.get('status') == 'complete' \
            else (ref.get('status') if ref.get('status') != 'pass' else 'running/pending')
        rows.append(f"| {p['R_angstrom']:.2f} | {X.g(gap, '.5f')} | {X.g(rec['nac_norm_fci'], '.4f')} | "
                    + ' | '.join(f"{X.err_cell(resp[q], 'production')} / {X.err_cell(resp[q])}"
                                 for q in ('grad_s0', 'grad_s1', 'nac_01'))
                    + f" | {status} |")
    # summary over finished points
    fin = {q: [(d['R_angstrom'], d['responses'][q]['final']['error'], d['gap_Eh'])
               for d in data_pts if (d['responses'][q].get('final') or {}).get('error') is not None] for q in X.QUANT}
    prod = {q: [(d['R_angstrom'], d['responses'][q]['production']['error'], d['responses'][q]['production']['rho'],
                 d['gap_Eh']) for d in data_pts
                if (d['responses'][q].get('production') or {}).get('error') is not None] for q in X.QUANT}
    gaps = [(d['gap_Eh'], d['R_angstrom']) for d in data_pts if d['gap_Eh'] is not None]
    lines = ['## LiF ionic/covalent 1Σ+ avoided crossing (SA-2)', '',
             f"Li at the origin, F on +z; 6-31+G*; sigma-only CAS(2,2) (F 2pσ, Li 2s; every π orbital inactive, so both "
             f"states are 1Σ+); SA-2 equal weights; state M = {grid.get('state_M')}, response M_z = {grid.get('response_Mz')}, "
             f"tolerance {grid.get('tol')} or stall (window 3, factor 2); every FGMRES iterate assembled. "
             'Reference: FCI-based SA-CASSCF from the DMRG orbitals (PySCF gradient and NAC modules). '
             'The MPS is exact for this active space, so every deviation comes from the response residual; the scan '
             'tests how the residual-to-error relation behaves as the S0/S1 gap closes.', '']
    if gaps:
        gmin = min(gaps)
        lines.append(f'Smallest SA-2 gap on the grid: {gmin[0]:.6f} Eh at R = {gmin[1]:.2f} Å '
                     f'({len([d for d in data_pts if d["gap_Eh"] is not None])}/{len(data_pts)} points with energies).')
        lines.append('')
    for q in X.QUANT:
        if fin[q]:
            worst = max(fin[q], key=lambda t: t[1])
            lines.append(f"- {X.LABEL[q]} final: largest error {worst[1]:.2e} at R = {worst[0]:.2f} Å over {len(fin[q])} points.")
        if prod[q]:
            worst = max(prod[q], key=lambda t: t[1])
            ratio = [e / r for _, e, r, _ in prod[q] if r]
            lines.append(f"- {X.LABEL[q]} at the first iterate with ρ ≤ 1e-5: largest error {worst[1]:.2e} at "
                         f"R = {worst[0]:.2f} Å; error/ρ from {min(ratio):.1e} to {max(ratio):.1e}.")
    lines += ['', 'Errors: gradients = largest Cartesian deviation (Eh/a0); NAC = Euclidean norm after one sign choice '
              '(1/a0). Each cell: first iterate with ρ ≤ 1e-5 (ρ, iteration) / last iterate (ρ).', '',
              '| R (Å) | ΔE (Eh) | ‖d01‖ FCI | ∇E0 error | ∇E1 error | d01 error | status |',
              '|---|---|---|---|---|---|---|', *rows, '']
    fig = dict(R_angstrom=[d['R_angstrom'] for d in data_pts], gap_Eh=[d['gap_Eh'] for d in data_pts],
               e_states_fci=[d['fci'].get('e_states') for d in data_pts],
               e_states_dmrg=[d['ref'].get('e_states') for d in data_pts],
               nac_norm_fci=[d['nac_norm_fci'] for d in data_pts],
               final_error={q: [(d['responses'][q].get('final') or {}).get('error') for d in data_pts] for q in X.QUANT},
               final_rho={q: [d['responses'][q].get('final_rho') for d in data_pts] for q in X.QUANT},
               production_error={q: [(d['responses'][q].get('production') or {}).get('error') for d in data_pts]
                                 for q in X.QUANT},
               production_rho={q: [(d['responses'][q].get('production') or {}).get('rho') for d in data_pts]
                               for q in X.QUANT},
               series={f"{d['R_angstrom']:.2f}": {q: [dict(rho=s['rho'], error=s['error'], iteration=s['iteration'])
                                                     for s in d['responses'][q]['series']] for q in X.QUANT}
                       for d in data_pts},
               points=[dict({k: v for k, v in d.items() if k != 'responses'},
                            responses={q: X.strip_series(r) for q, r in d['responses'].items()}) for d in data_pts])
    return dict(group='lif', title='LiF avoided crossing', markdown='\n'.join(lines), data=fig)
