"""Shared read-only helpers for the group collectors (lif, basis).

Conventions (same as the manuscript's Table of FCI comparisons and fci_table.py):
  gradient error = largest absolute Cartesian component of (MPS - reference), Eh/a0;
  NAC error      = Euclidean norm of (MPS - s*reference), s = +1 or -1 chosen to minimize it, 1/a0;
  both also reported as L2 / max-abs / relative L2.  rho = true relative residual of the response.
  FCI reference NAC = PySCF state=(0,1), <1|d0/dR>, CSF term included, not multiplied by dE.
The 'production' iterate of a response is the first stored iterate with rho <= 1e-5; 'final' is the
last stored iterate of the last attempt.  Nothing here calls Slurm or writes into a run directory.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

PROD_TOL = 1e-5
QUANT = ('grad_s0', 'nac_01', 'grad_s1')
LABEL = {'grad_s0': 'grad E0', 'grad_s1': 'grad E1', 'nac_01': 'd01'}


def jload(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def npz_value(p, key='value'):
    try:
        with np.load(p, allow_pickle=False) as z:
            return np.array(z[key], float)
    except Exception:
        return None


def compare(dm, ref, quantity):
    if dm is None or ref is None or np.shape(dm) != np.shape(ref):
        return None
    if quantity.startswith('nac'):
        lp, lm = np.linalg.norm(dm - ref), np.linalg.norm(dm + ref)
        s = 1 if lp <= lm else -1
        d = dm - s * ref
        out = dict(phase=s)
    else:
        d = dm - ref
        out = {}
    nr = float(np.linalg.norm(ref))
    out.update(max_abs=float(np.max(np.abs(d))), L2=float(np.linalg.norm(d)),
               rel_L2=float(np.linalg.norm(d) / nr) if nr > 0 else None, ref_L2=nr, ref_max_abs=float(np.max(np.abs(ref))))
    out['error'] = out['L2'] if quantity.startswith('nac') else out['max_abs']
    return out


def attempts(out):
    out = Path(out)
    res = [out] + sorted((p for p in out.parent.glob(out.name + '_r*') if p.is_dir()),
                         key=lambda p: int(p.name.rsplit('_r', 1)[1]))
    return [p for p in res if p.exists()]


def ref_summary(ref_dir):
    ref_dir = Path(ref_dir)
    r = jload(ref_dir / 'result.json')
    if r is None:
        return dict(status='missing')
    out = dict(status='pass' if r.get('pass') else ('failed' if r.get('complete') else 'running'),
               error=r.get('error'), wall_s=r.get('wall_s'), peak_rss_gib=(r.get('max_rss_KiB') or 0) / 1024 ** 2,
               state_m=(r.get('arguments') or {}).get('state_m'), basis=(r.get('system') or {}).get('basis'))
    b = r.get('build') or {}
    out.update(orbital_gradient_norm=b.get('orbital_gradient_norm'),
               orbital_gradient_tolerance=b.get('orbital_gradient_tolerance'),
               health=(b.get('build_health') or {}).get('overall'))
    try:
        with np.load(ref_dir / 'reference.npz', allow_pickle=False) as z:
            out['e_states'] = [float(x) for x in z['e_states']]
            out['ncas'] = int(z['ncas'])
            out['nelecas'] = [int(x) for x in z['nelecas']]
    except Exception:
        pass
    return out


def fci_summary(fci_dir):
    fci_dir = Path(fci_dir)
    r = jload(fci_dir / 'result.json')
    if r is None:
        return dict(status='missing')
    st = r.get('stages') or {}
    cas = st.get('casscf') or {}
    out = dict(status='complete' if r.get('complete') else ('failed' if r.get('error') else 'running'),
               error=r.get('error'), e_states=r.get('fci_e_states') or cas.get('e_states'),
               casscf_qualified=cas.get('qualified'), orbital_gradient_norm=cas.get('orbital_gradient_norm'),
               ci_eigen_residuals=cas.get('ci_eigen_residuals'), s2=cas.get('s2'),
               e_dmrg_minus_fci=cas.get('e_dmrg_minus_fci'), n_determinants=r.get('n_determinants'),
               nac_csf_term_norm=(st.get('nac_01') or {}).get('csf_term_norm'),
               energy_gap_Eh=(st.get('nac_01') or {}).get('energy_gap_Eh'))
    walls = {k: v.get('wall_s') for k, v in st.items() if isinstance(v, dict) and v.get('wall_s') is not None}
    out['wall_s'] = walls
    out['wall_total_s'] = sum(walls.values()) if walls else None
    out['peak_rss_gib'] = max([float(v.get('peak_rss_gib') or 0) for v in st.values() if isinstance(v, dict)] + [0.0])
    out['cg_converged'] = {q: (st.get(q) or {}).get('cg_converged') for q in QUANT}
    return out


def fci_value(fci_dir, quantity):
    return npz_value(Path(fci_dir) / f'{quantity}.npz')


def response(step_out, ref_value, quantity, prod_tol=PROD_TOL):
    """Iterate series and summary of one response step (all attempts DIR, DIR_r1, ...)."""
    ats = attempts(step_out)
    if not ats:
        return dict(status='missing', series=[])
    series, walls, peaks = [], 0.0, 0.0
    last = None
    for k, d in enumerate(ats):
        r = jload(d / 'result.json') or {}
        last = r
        walls += float(r.get('total_wall_s') or (r.get('meter') or {}).get('wall_s') or 0.0)
        peaks = max(peaks, float(r.get('peak_rss_gib') or 0.0))
        for j in sorted((d / 'derivatives').glob('iter_*.json')):
            rec = jload(j) or {}
            v = npz_value(j.with_suffix('.npz'))
            c = compare(v, ref_value, quantity)
            series.append(dict(attempt=k, iteration=rec.get('iteration'), rho=rec.get('true_residual_relative'),
                               wall_since_start_s=rec.get('wall_since_start_s'),
                               change_vs_previous_max_abs=rec.get('change_vs_previous_iterate_max_abs'),
                               error=None if c is None else c['error'], max_abs=None if c is None else c['max_abs'],
                               L2=None if c is None else c['L2'], rel_L2=None if c is None else c['rel_L2'],
                               norm=rec.get('norm')))
    fin = compare(npz_value(ats[-1] / 'derivative.npz'), ref_value, quantity)
    out = dict(status='complete' if last.get('complete') else 'running', stop_reason=last.get('stop_reason'),
               attempts=len(ats), iterations=len(series), final_rho=last.get('final_true_residual_relative'),
               final=fin, wall_s=walls, peak_rss_gib=peaks, threads=last.get('threads'), response_M=last.get('response_M'),
               tol=last.get('tol'), series=series)
    prod = next((s for s in series if s['rho'] is not None and s['rho'] <= prod_tol), None)
    out['production'] = prod
    errs = [(s['error'], s['rho']) for s in series if s['error'] is not None and s['rho']]
    if errs:
        out['error_over_rho_max'] = max(e / r for e, r in errs)
    return out


def g(x, fmt='.2e'):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return '–'
    try:
        return format(float(x), fmt)
    except (TypeError, ValueError):
        return str(x)


def err_cell(resp, which='final'):
    if not resp or resp.get('status') == 'missing':
        return 'pending'
    if which == 'final':
        c = resp.get('final')
        return f"{g(c['error'])} ({g(resp.get('final_rho'), '.1e')})" if c else 'pending'
    p = resp.get('production')
    return f"{g(p['error'])} ({g(p['rho'], '.1e')}, it {p['iteration']})" if p and p.get('error') is not None else '–'


def strip_series(resp):
    return {k: v for k, v in (resp or {}).items() if k != 'series'}
