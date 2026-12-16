#!/usr/bin/env python
"""Build the C8 calibration ladder (error vs FCI against tolerance and M_z).

Each prod_driver run solved to a tight tolerance with --assemble-every, so the
derivative a run at tolerance t would return is the first retained iterate with
true relative residual < t (same deterministic FGMRES sequence up to that point).
usage: c8_ladder.py OUTSTEM RUN_DIR [RUN_DIR ...]
"""
import csv
import json
import sys
from pathlib import Path

TOLS = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
out = Path(sys.argv[1])
table = []
for d in map(Path, sys.argv[2:]):
    res = json.loads((d / 'result.json').read_text()) if (d / 'result.json').exists() else {}
    rows = [json.loads(x) for x in (d / 'iterations.jsonl').read_text().splitlines()] if (d / 'iterations.jsonl').exists() else []
    q = res.get('quantity')
    asm = 0.0
    for r in rows:
        asm += r.get('assembly_wall_s') or 0.0
        r['solver_wall_excl_assembly_s'] = r['wall_since_start_s'] - asm
    for t in TOLS:
        hit = next((r for r in rows if r.get('comparison_to_target') and r.get('best_true_residual_relative') is not None
                    and r['best_true_residual_relative'] < t), None)
        cmp = (hit or {}).get('comparison_to_target') or {}
        table.append(dict(run=d.name, quantity=q, state=res.get('state'), pair=res.get('pair'), M_z=res.get('response_M'),
                          tol=t, reached=hit is not None,
                          iteration=(hit or {}).get('iteration'),
                          r=(hit or {}).get('best_true_residual_relative'),
                          error=cmp.get('max_abs_error') if q == 'gradient' else cmp.get('L2_error'),
                          error_kind='max|g-g_FCI| Eh/Bohr' if q == 'gradient' else '||d-d_FCI||_2 Bohr^-1 (phase aligned)',
                          solver_wall_s=(hit or {}).get('solver_wall_excl_assembly_s'),
                          peak_rss_gib=(hit or {}).get('peak_rss_gib')))
    if rows:
        last = rows[-1]
        table.append(dict(run=d.name, quantity=q, M_z=res.get('response_M'), tol='final', reached=True,
                          iteration=last.get('iteration'), r=last.get('best_true_residual_relative'),
                          error=((res.get('final_derivative') or {}).get('comparison_to_target') or {}).get(
                              'max_abs_error' if q == 'gradient' else 'L2_error'),
                          stop_reason=res.get('stop_reason'), total_wall_s=res.get('total_wall_s')))
Path(str(out) + '.json').write_text(json.dumps(table, indent=1) + '\n')
keys = sorted({k for r in table for k in r})
with open(str(out) + '.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(table)
for r in table:
    print(f"{r['run']:22s} M={r.get('M_z')!s:5s} tol={r['tol']!s:7s} it={r.get('iteration')!s:4s} r={r.get('r')!s:24s} err={r.get('error')}")
