#!/usr/bin/env python
"""Merge the extra benchmark groups into RESULTS.md and results_figdata.json.

Each subdirectory of this directory that contains collect_group.py is one group (lif,
basis).  collect_group.collect(group_dir) returns a dict with keys
  group (str), title (str), markdown (str: one RESULTS.md section), data (JSON-serialisable dict).
This script imports every group collector and writes
  RESULTS.md             header, conventions and one section per group
  results_figdata.json   {"generated": ..., "status": {...}, "groups": {group: data}}  (input for the figures)
Read-only on all run directories; safe to rerun at any time (unfinished jobs appear as pending).

usage: python collect.py [--groups lif basis]
"""
from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import math
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ['lif', 'basis']
CONVENTIONS = (
    'Conventions: reference = FCI-based SA-CASSCF (exact CI; PySCF SA-CASSCF gradient and NAC modules) at the same '
    'geometry, basis, active space and state weights as the MPS calculation. Gradient error = largest absolute '
    'Cartesian component of (MPS - reference) in Eh/a0. NAC error = Euclidean norm of (MPS - reference) after one '
    'global sign alignment. rho = relative true residual of the response equations, ||H x - b|| / ||b||. '
    'M = state bond dimension, M_z = response bond dimension. The reference NAC is PySCF state=(0,1), <1|d0/dR>, '
    'with the CSF term, not multiplied by the energy gap. Two points of each response history are reported and '
    'named as such: the first stored iterate with rho <= 1e-5 (selected after the fact from the stored history) and '
    'the actual end point (last stored iterate with the recorded stop reason: converged, stalled, max_iter, or a '
    'signal). FCI quality is reported as measured (CI eigen-residuals, orbital gradient, CG convergence flags).')


def jsonable(o):
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        np = None
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if np is not None:
        if isinstance(o, np.ndarray):
            return jsonable(o.tolist())
        if isinstance(o, np.generic):
            return jsonable(o.item())
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, Path):
        return str(o)
    return o


def load(group_dir):
    spec = importlib.util.spec_from_file_location(f'collect_group_{group_dir.name}', group_dir / 'collect_group.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--groups', nargs='*', default=None, help='subset of groups (default: all found)')
    a = ap.parse_args()
    dirs = [p for p in HERE.iterdir() if p.is_dir() and (p / 'collect_group.py').exists()]
    dirs.sort(key=lambda p: (ORDER.index(p.name) if p.name in ORDER else len(ORDER), p.name))
    if a.groups:
        dirs = [p for p in dirs if p.name in a.groups]
    now = datetime.datetime.now().isoformat(timespec='seconds')
    sections, data, status = [], {}, {}
    for d in dirs:
        try:
            r = load(d).collect(d)
            name = r.get('group') or d.name
            sections.append((r.get('markdown') or f'## {name}\n\n(no output)\n').rstrip() + '\n')
            data[name] = jsonable(r.get('data') or {})
            status[name] = 'ok'
        except Exception as exc:
            sections.append(f'## {d.name}\n\nCollector failed: `{exc!r}`\n\n```\n{traceback.format_exc()}```\n')
            status[d.name] = f'failed: {exc!r}'
    missing = [] if a.groups else [g for g in ORDER if g not in status]
    head = [f'# Extra benchmarks: results (generated {now})', '',
            'Groups: ' + (', '.join(f'{k} ({v})' for k, v in status.items()) or 'none found')
            + (f"; no collector yet: {', '.join(missing)}" if missing else ''), '', CONVENTIONS, '']
    ledger = HERE / 'JOBS.json'
    if ledger.exists():
        try:
            jobs = json.loads(ledger.read_text()).get('jobs', [])
            head += ['Slurm jobs (ledger JOBS.json): ' + ', '.join(f"{j['name']} {j['jobid']}" for j in jobs), '']
            status['jobs'] = {j['name']: j['jobid'] for j in jobs}
        except Exception as exc:  # the ledger is informational only
            head += [f'(JOBS.json unreadable: {exc!r})', '']
    (HERE / 'RESULTS.md').write_text('\n'.join(head) + '\n' + '\n'.join(sections))
    (HERE / 'results_figdata.json').write_text(json.dumps(dict(generated=now, status=status, groups=data), indent=1) + '\n')
    print(f'RESULTS.md and results_figdata.json written; groups: {status}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
