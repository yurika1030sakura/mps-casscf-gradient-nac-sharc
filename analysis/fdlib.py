"""Shared helpers for the P1/P2 collectors: run-directory reading, comparisons, BLA finite differences.

Read-only on every input.  No acceptance gates: every record is reported with its numbers.

FD endpoint directories are named  bla_h<h>_<variant>_<m|p>  (variant std | tight; an older
bla_h<h>_<m|p> name counts as std).  Each holds a pi_displace.py result.json (+ point.npz).
Central differences D(h) per variant; Richardson R = [4 D(h) - D(2h)] / 3 over std steps; the
reference value R_f uses the smallest std pair; its resolution is the larger of
  |R_f - R_c|                (R_c = next coarser Richardson pair, if a third step exists) and
  |D_tight(h) - D_std(h)|    (endpoint convergence, at the smallest std step h, if a tight pair exists).
NAC by overlap differences: O~[I,J] = <Psi_I(R0) | Psi_J'(R0 +- h q)> with the displaced root J'
matched to reference root J and its sign fixed so that O~[J,J] > 0; dO = (O~+ - O~-) / 2h ~ <Psi_I|dPsi_J/dq>.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
_FD_NAME = re.compile(r'^bla_h(?P<h>[0-9.]+(?:e-?[0-9]+)?)(?:_(?P<var>std|tight))?_(?P<s>[mp])$')


def jload(p):
    try:
        return json.loads(Path(p).read_text())
    except FileNotFoundError:
        return None


def attempts(out):
    out = Path(out)
    res = [out] + sorted((p for p in out.parent.glob(out.name + '_r*') if p.is_dir() and p.name.rsplit('_r', 1)[1].isdigit()),
                         key=lambda p: int(p.name.rsplit('_r', 1)[1]))
    return [p for p in res if p.exists()]


def newest_checkpoint(out):
    """Newest saved response (finalresp.npz + response_mps.tar.gz) over all attempts of a prod step."""
    for a in reversed(attempts(out)):
        ck = sorted((a / 'checkpoints').glob('iter_*'))
        ck = [c for c in ck if (c / 'finalresp.npz').exists() and (c / 'response_mps.tar.gz').exists()]
        if ck:
            return ck[-1]
    return None


def bla_direction(atoms, coords):
    # Use the exact direction stored with the displaced points.
    n = list(atoms).count("C")
    with np.load(ROOT / f"inputs/C{n}/directions.npz", allow_pickle=False) as z:
        np.testing.assert_allclose(z["coords_bohr"], coords, rtol=0, atol=1e-11)
        return z["bla"].copy()


def compare(value, target, quantity):
    value, target = np.asarray(value, float), np.asarray(target, float)
    if value.shape != target.shape:
        return dict(error=f'shape {value.shape} vs {target.shape}')
    if quantity.startswith('nac'):
        ep, em = np.linalg.norm(value - target), np.linalg.norm(value + target)
        ph = 1 if ep <= em else -1
        d = value - ph * target
        return dict(phase=ph, L2_error=float(np.linalg.norm(d)), max_abs_error=float(np.max(np.abs(d))),
                    target_L2=float(np.linalg.norm(target)),
                    relative_L2_error=float(np.linalg.norm(d) / max(np.linalg.norm(target), 1e-300)))
    d = value - target
    return dict(max_abs_error=float(np.max(np.abs(d))), L2_error=float(np.linalg.norm(d)),
                target_max_abs=float(np.max(np.abs(target))))


def read_iterations(path):
    rows = []
    p = Path(path)
    if not p.exists():
        return rows
    for line in p.read_text().splitlines():
        rows.append(json.loads(line))
    return rows


def read_prod_run(out):
    """All attempts of one prod_driver(_p1) step: final derivative, per-iterate derivatives, cost."""
    at = attempts(out)
    rec = dict(dir=str(out), attempts=[str(a) for a in at], exists=bool(at))
    if not at:
        return rec
    iters, per_it = [], []
    wall_offset = 0.0
    total = dict(total_wall_s=0.0, solve_wall_s=0.0, assembly_wall_s=0.0, reference_restore_s=0.0, checkpoint_io_s=0.0)
    peaks, cores = [], []
    for k, a in enumerate(at):
        r = jload(a / 'result.json') or {}
        for js in sorted((a / 'derivatives').glob('iter_*.json')):
            d = jload(js) or {}
            npz = js.with_suffix('.npz')
            if not npz.exists():
                continue
            with np.load(npz, allow_pickle=False) as z:
                v = np.array(z['value'])
            iters.append(dict(attempt=k, iteration=d.get('iteration'), r=d.get('true_residual_relative'),
                              wall_since_start_s=(d.get('wall_since_start_s') or 0.0) + wall_offset,
                              assembly_wall_s=d.get('assembly_wall_s'), path=str(npz), value=v))
        for x in read_iterations(a / 'iterations.jsonl'):
            per_it.append(dict(attempt=k, iteration=x.get('iteration'), iteration_wall_s=x.get('iteration_wall_s'),
                               wall_since_start_s=(x.get('wall_since_start_s') or 0.0) + wall_offset,
                               r=x.get('best_true_residual_relative'), response_bond_dim=x.get('response_bond_dim'),
                               rss_gib=x.get('rss_gib'), peak_rss_gib=x.get('peak_rss_gib'),
                               effective_cores=x.get('interval_effective_cores'),
                               scratch_used_gib=x.get('scratch_used_by_job_gib'), scratch_free_gib=x.get('scratch_free_gib'),
                               assembly_wall_s=x.get('assembly_wall_s')))
        st = r.get('stages', {})
        total['total_wall_s'] += float(r.get('total_wall_s') or 0.0)
        total['solve_wall_s'] += float((st.get('response_solve') or {}).get('wall_s') or 0.0)
        total['assembly_wall_s'] += float((st.get('derivative_assembly') or {}).get('wall_s') or 0.0)
        total['reference_restore_s'] += float((st.get('reference_restore') or {}).get('wall_s') or 0.0)
        total['checkpoint_io_s'] += float((st.get('checkpoint_io') or {}).get('wall_s') or 0.0)
        if r.get('peak_rss_gib'):
            peaks.append(float(r['peak_rss_gib']))
        if (r.get('meter') or {}).get('effective_cores_total'):
            cores.append(float(r['meter']['effective_cores_total']))
        wall_offset += float(r.get('total_wall_s') or 0.0)
    last = at[-1]
    r = jload(last / 'result.json') or {}
    rec.update(complete=bool(r.get('complete')), stop_reason=r.get('stop_reason'), stall=r.get('stall'),
               final_r=r.get('final_true_residual_relative'), iterations_last_attempt=r.get('iterations'),
               response_M=r.get('response_M'), tol=r.get('tol'), threads=r.get('threads'),
               peak_rss_gib=max(peaks) if peaks else None, effective_cores=cores[-1] if cores else None,
               job=(r.get('runtime') or {}).get('slurm_job_id'), host=(r.get('runtime') or {}).get('host'),
               error=r.get('error') or r.get('solver_error'), reference=r.get('reference'), **total)
    hist = r.get('solver_history') or []
    rec['response_bond_dims'] = [((h.get('certificate') or {}).get('response_bond_dim')) for h in hist if h.get('checked')]
    if (last / 'derivative.npz').exists():
        with np.load(last / 'derivative.npz', allow_pickle=False) as z:
            rec['final_value'] = np.array(z['value'])
            rec['coords_bohr'] = np.array(z['coords_bohr'])
            rec['atoms'] = [str(x) for x in z['atoms'].tolist()]
    rec['iterates'] = iters
    rec['per_iteration'] = per_it
    return rec


def fd_points(dirs):
    pts = []
    for d in dirs:
        d = Path(d)
        m = _FD_NAME.match(d.name)
        variant = (m.group('var') or 'std') if m else ('tight' if 'tight' in d.name else 'std')
        r = jload(d / 'result.json')
        if not r:
            pts.append(dict(dir=str(d), variant=variant, missing=True))
            continue
        b = r.get('build') or {}
        row = dict(dir=str(d), variant=variant, h=float(r.get('h_Bohr')), sign=int(r.get('sign')),
                   complete=r.get('complete'), passed=r.get('pass'), checks=r.get('checks'), wall_s=r.get('wall_s'),
                   build_wall_s=r.get('build_call_wall_s'), peak_rss_gib=r.get('peak_rss_gib'), error=r.get('error'),
                   orbital_tol=r.get('orbital_tol'), sweep_tol=r.get('sweep_tol'), davidson_tol=r.get('davidson_tol'),
                   failed_builds=r.get('failed_builds'), orbital_gradient_norm=b.get('orbital_gradient_norm'),
                   state_m=r.get('state_m'), threads=r.get('threads'),
                   job=(r.get('runtime') or {}).get('slurm_job_id'), active_sigma_min=r.get('active_sigma_min'))
        if r.get('e_states') is not None and r.get('raw_state_overlaps') is not None:
            row.update(e=np.asarray(r['e_states'], float), O=np.asarray(r['raw_state_overlaps'], float),
                       perm=np.asarray(r['state_permutation'], int), min_matched=r.get('minimum_matched_state_overlap'))
        q = d / 'point.npz'
        if q.exists():
            with np.load(q, allow_pickle=False) as z:
                row['q'] = np.array(z['q'])
        pts.append(row)
    return pts


def aligned_overlap(p):
    """O~[I,J] = <ref_I | disp_J'>, disp state J' = the displaced root matched to reference root J,
    sign-aligned so that O~[J,J] > 0."""
    O, perm = p['O'], p['perm']
    n = O.shape[0]
    out = np.zeros((n, n))
    for J in range(n):
        col = O[:, perm[J]]
        out[:, J] = (1.0 if col[J] >= 0 else -1.0) * col
    return out


def _central(pp, pm, h):
    Op, Om = aligned_overlap(pp), aligned_overlap(pm)
    dO = (Op - Om) / (2 * h)
    return dict(h=h, dE=((pp['e'] - pm['e']) / (2 * h)).tolist(),
                nac_0d1=float(dO[0, 1]), nac_1d0=float(dO[1, 0]),
                nac_antisym_0d1=float(0.5 * (dO[0, 1] - dO[1, 0])),
                nac_symmetric_part=float(0.5 * (dO[0, 1] + dO[1, 0])),
                overlap_derivative_matrix=dO.tolist(),
                min_matched_overlap=min(pp.get('min_matched') or 1, pm.get('min_matched') or 1),
                endpoint_wall_s=[pm.get('wall_s'), pp.get('wall_s')],
                endpoint_peak_rss_gib=[pm.get('peak_rss_gib'), pp.get('peak_rss_gib')],
                endpoint_orbital_gradient=[pm.get('orbital_gradient_norm'), pp.get('orbital_gradient_norm')],
                endpoint_orbital_tol=[pm.get('orbital_tol'), pp.get('orbital_tol')])


def fd_analysis(pts):
    """Central differences per (variant, h), Richardson over std steps, reference value + resolution."""
    groups = {}
    for p in pts:
        if p.get('missing') or not p.get('passed') or 'e' not in p or 'O' not in p:
            continue
        groups.setdefault((p['variant'], p['h']), {})[p['sign']] = p
    central = {k: _central(d[1], d[-1], k[1]) for k, d in groups.items() if 1 in d and -1 in d}
    std = sorted(h for (v, h) in central if v == 'std')

    def richardson(variant):
        hs = sorted(h for (v, h) in central if v == variant)
        res = {}
        for h in hs:
            h2 = next((x for x in hs if abs(x - 2 * h) < 1e-12), None)
            if h2 is None:
                continue
            a, b = central[(variant, h)], central[(variant, h2)]
            res[f'{h:g}/{h2:g}'] = dict(h=h, h2=h2, dE=((4 * np.array(a['dE']) - np.array(b['dE'])) / 3).tolist(),
                                        nac_antisym_0d1=(4 * a['nac_antisym_0d1'] - b['nac_antisym_0d1']) / 3,
                                        coarse_minus_fine_central_dE=(np.array(b['dE']) - np.array(a['dE'])).tolist())
        return res
    rich = richardson('std')
    rich_tight = richardson('tight')
    out = dict(central={f'{v}:{h:g}': c for (v, h), c in sorted(central.items())}, richardson=rich,
               richardson_tight=rich_tight,
               n_points=len(pts), n_passed=sum(1 for p in pts if p.get('passed')),
               not_passed=[dict(dir=p['dir'], error=p.get('error'), checks=p.get('checks'))
                           for p in pts if not p.get('passed')])
    keys = sorted(rich, key=lambda k: rich[k]['h'])
    if keys:
        f = rich[keys[0]]
        best = dict(kind='richardson', pair=keys[0], h=f['h'], dE=f['dE'], nac_antisym_0d1=f['nac_antisym_0d1'])
    elif std:
        c = central[('std', std[0])]
        best = dict(kind='central (no Richardson pair)', pair=f'{std[0]:g}', h=std[0], dE=c['dE'],
                    nac_antisym_0d1=c['nac_antisym_0d1'])
    else:
        return out
    terms = {}
    if len(keys) >= 2:
        c = rich[keys[1]]
        terms['richardson_fine_minus_coarse'] = dict(pairs=[keys[0], keys[1]],
                                                     dE=(np.array(best['dE']) - np.array(c['dE'])).tolist(),
                                                     nac=best['nac_antisym_0d1'] - c['nac_antisym_0d1'])
    hmin = best['h']
    if ('tight', hmin) in central and ('std', hmin) in central:
        t, s = central[('tight', hmin)], central[('std', hmin)]
        terms['tight_minus_std_central'] = dict(h=hmin, dE=(np.array(t['dE']) - np.array(s['dE'])).tolist(),
                                                nac=t['nac_antisym_0d1'] - s['nac_antisym_0d1'])
    if keys:
        terms['richardson_minus_finest_central'] = dict(
            h=hmin, dE=(np.array(best['dE']) - np.array(central[('std', hmin)]['dE'])).tolist(),
            nac=best['nac_antisym_0d1'] - central[('std', hmin)]['nac_antisym_0d1'],
            note='size of the extrapolation itself (not part of the resolution)')
    res = {k: v for k, v in terms.items() if k != 'richardson_minus_finest_central'}
    if res:
        best['resolution'] = dict(dE=np.max([np.abs(v['dE']) for v in res.values()], axis=0).tolist(),
                                  nac=max(abs(v['nac']) for v in res.values()), from_terms=sorted(res))
    best['terms'] = terms
    out['best'] = best
    if rich_tight:  # the same Richardson estimate from the tight endpoints (alternative reference value)
        kt = sorted(rich_tight, key=lambda k: rich_tight[k]['h'])[0]
        t = rich_tight[kt]
        out['best_tight'] = dict(kind='richardson (tight endpoints)', pair=kt, h=t['h'], dE=t['dE'],
                                 nac_antisym_0d1=t['nac_antisym_0d1'],
                                 tight_minus_std_reference=dict(dE=(np.array(t['dE']) - np.array(best['dE'])).tolist(),
                                                                nac=t['nac_antisym_0d1'] - best['nac_antisym_0d1']))
    return out


def analytic_vs_fd(value, q, fd, quantity, state=None, key='best'):
    """Directional analytic value vs the FD reference fd[key] ('best' = SI protocol, 'best_tight' = tight
    endpoints) and every central difference."""
    a = float(np.sum(np.asarray(value) * q))
    best = fd.get(key)
    rec = dict(analytic=a)
    if not best:
        return rec
    if quantity == 'nac_01':
        ref = best['nac_antisym_0d1']
        ph = 1 if abs(a - ref) <= abs(a + ref) else -1
        rec.update(fd_reference=ref, fd_kind=best['kind'], sign_relation=ph, analytic_minus_fd=a - ph * ref,
                   resolution=(best.get('resolution') or {}).get('nac'))
        rec['minus_central'] = {k: a - ph * c['nac_antisym_0d1'] for k, c in fd['central'].items()}
    else:
        ref = best['dE'][state]
        rec.update(fd_reference=ref, fd_kind=best['kind'], analytic_minus_fd=a - ref,
                   resolution=None if not best.get('resolution') else best['resolution']['dE'][state])
        rec['minus_central'] = {k: a - c['dE'][state] for k, c in fd['central'].items()}
    return rec


def strip(obj):
    """Drop numpy arrays (kept in npz) for JSON."""
    if isinstance(obj, dict):
        return {k: strip(v) for k, v in obj.items() if not isinstance(v, np.ndarray)}
    if isinstance(obj, list):
        return [strip(v) for v in obj]
    return obj


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj
