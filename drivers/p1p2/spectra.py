#!/usr/bin/env python
"""Bond-resolved Schmidt (singular-value) spectra of state MPSs Psi_I and CI-response MPSs z_I.

For every requested MPS (the reference roots REFROOT<i> of --reference, and the CI blocks
z_0..z_{n-1} of each --response checkpoint) the native block2 SU(2) MPS is converted with the
engine's own importer (mps_svd_rounding.import_native_private: one-site, right-S centre, trivial
singlet embedding, pyblock2.algebra tensors), brought to right-canonical form (centre on site 0)
and swept left to right with one untruncated sector SVD per bond.  Because every tensor right of
the centre is right-canonical, the singular values at bond b (between sites b and b+1) are the
exact reduced Schmidt values of that MPS across that bond.  Nothing is truncated.

SU(2) convention: a reduced singular value sigma in a bond sector of spin S stands for 2S+1
full (Sz) Schmidt values sigma/sqrt(2S+1); sum(sigma^2) = <MPS|MPS>.  M (state) and M_z
(response) count reduced multiplets, so the truncation error of keeping k multiplets is
eps(k) = sum_{i>k} sigma_i^2 / sum_i sigma_i^2 (sigma sorted over all sectors).  Entanglement
entropy uses the full spectrum: S_vN = -sum p_i ln(p_i/(2S_i+1)), p_i = sigma_i^2/sum sigma^2.

Outputs (in --out): spectra.npz (per label and bond: sorted singular values and 2S labels),
spectra_summary.json (eps(k) at k = 8..8192, k needed for eps < 1e-4..1e-14, entropy, the
MPS's stored bond dimensions, norms, provenance).  Read-only on every input.
--response DIR may be a saved response or a prod_driver step directory (newest checkpoint is used).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import common as C  # noqa: E402

KS = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
EPS = [1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14]


def bond_spectra(alg):
    """alg: pyblock2.algebra MPS (owned copy, modified).  Returns per bond (sigma, twos)."""
    from pyblock2.algebra.core import Tensor, SubTensor
    from checked_sector_svd import checked_svd
    alg.canonicalize(0)
    out = []
    n = alg.n_sites
    for site in range(n - 1):
        t = alg.tensors[site]
        groups = {}
        for b in t.blocks:
            groups.setdefault(b.q_labels[-1], []).append(b)
        left, right, sig, twos = [], {}, [], []
        for label, blocks in groups.items():
            shapes = [int(np.prod(b.reduced.shape[:-1])) for b in blocks]
            mat = np.concatenate([b.reduced.reshape((s, -1)) for s, b in zip(shapes, blocks)], axis=0)
            u, s, vh, _info = checked_svd(mat, context={'site': site, 'right_sector': str(label)})
            sig.append(s)
            tw = int(getattr(label, 'twos', 0))
            twos.append(np.full(len(s), tw, dtype=np.int16))
            pieces = np.split(u, np.cumsum(shapes[:-1]).astype(int), axis=0)
            for q, b in zip(pieces, blocks):
                left.append(SubTensor(q_labels=b.q_labels, reduced=q.reshape(b.reduced.shape[:-1] + (u.shape[1],))))
            right[label] = s[:, None] * vh
        alg.tensors[site] = Tensor(blocks=left)
        alg.tensors[site + 1].left_multiply(right)
        s = np.concatenate(sig) if sig else np.zeros(0)
        tw = np.concatenate(twos) if twos else np.zeros(0, dtype=np.int16)
        order = np.argsort(-s, kind='stable')
        out.append((s[order], tw[order]))
    return out


def summarize(spec):
    rows = []
    for b, (s, tw) in enumerate(spec):
        w = s ** 2
        tot = float(w.sum())
        p = w / tot if tot > 0 else w
        tail = np.concatenate([np.cumsum(p[::-1])[::-1][1:], [0.0]])  # eps(k) for k = 1..len
        eps_k = {str(k): (float(tail[k - 1]) if k <= len(p) else 0.0) for k in KS}
        need = {f'{e:.0e}': int(np.argmax(tail < e) + 1) if np.any(tail < e) else int(len(p)) for e in EPS}
        mult = tw.astype(float) + 1.0
        nz = p > 0
        ent = float(-np.sum(p[nz] * np.log(p[nz] / mult[nz])))
        rows.append(dict(bond=b, n_multiplets=int(len(s)), n_full_states=int(mult.sum()), norm2=tot,
                         sigma_max=float(s[0]) / math.sqrt(tot) if len(s) else None,
                         sigma_min_rel=float(s[-1] / s[0]) if len(s) and s[0] > 0 else None,
                         eps_at_k=eps_k, k_for_eps=need, entropy_vN=ent))
    return rows


def resolve_response(d):
    """A saved response dir (finalresp.npz + response_mps.tar.gz), or a prod step dir (newest checkpoint of
    its newest attempt: DIR, DIR_r1, ...)."""
    d = Path(d)
    if (d / 'finalresp.npz').exists() and (d / 'response_mps.tar.gz').exists():
        return d
    import fdlib
    return fdlib.newest_checkpoint(d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--reference', type=Path, required=True)
    ap.add_argument('--label', required=True, help='system label, e.g. C12_M256')
    ap.add_argument('--response', nargs=2, action='append', default=[], metavar=('LABEL', 'DIR'),
                    help='saved response (finalresp.npz + response_mps.tar.gz); repeatable')
    ap.add_argument('--response-m', type=int, default=1024, help='only sets the response object (not used to truncate)')
    ap.add_argument('--no-states', action='store_true')
    ap.add_argument('--threads', type=int, default=None)
    ap.add_argument('--stack-mb', type=int, default=8000)
    ap.add_argument('--min-scratch-gib', type=float, default=5.0)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    threads = C.thread_count(a.threads)
    meter = C.Meter()
    R = dict(tool='spectra.py', argv=sys.argv, label=a.label, reference=str(a.reference), complete=False,
             items={}, errors={})
    sfile = a.out / 'spectra_summary.json'
    arrays = {}
    scratch = None

    def save():
        R['meter'] = meter.snap(since_last=False)
        R['peak_rss_gib'] = C.peak_rss_gib()
        C.write_json(sfile, R)
        if arrays:
            tmp = a.out / 'spectra.tmp.npz'
            np.savez_compressed(tmp, **arrays)
            tmp.replace(a.out / 'spectra.npz')
    try:
        C.import_engine()
        R['engine'] = C.engine_identity(verify_manifest=False)
        R['runtime'] = C.runtime_identity()
        scratch, R['scratch'] = C.make_scratch(a.min_scratch_gib, prefix='jpca-spec-')
        native = scratch / 'mps'
        from pyscf import lib
        lib.num_threads(threads)
        mol, mc, sol, ident = C.restore_reference(a.reference, native, threads, a.stack_mb)
        R['reference_identity'] = {k: ident.get(k) for k in ('source_npz_sha256', 'root_archive_sha256', 'orbital_gradient_norm')}
        obj = C.make_response(mc, sol, a.response_m)
        from mps_svd_rounding import import_native_private, max_bond
        items = []
        if not a.no_states:
            for i, ket in enumerate(getattr(obj, '_state_mps', None) or getattr(obj, '_mps_states')):
                items.append((f'{a.label}/Psi{i}', ket, dict(kind='state', root=i, stored_bond_dim=int(ket.info.bond_dim))))
        for lab, d in a.response:
            try:
                src = resolve_response(d)
                if src is None:
                    raise FileNotFoundError(f'no saved response under {d}')
                R.setdefault('resolved_sources', {})[lab] = str(src)
                vec, meta = C.load_saved_response(obj, src, native, label='SPEC')
            except Exception as exc:
                R['errors'][lab] = repr(exc)
                C.log('could not load', lab, d, repr(exc))
                continue
            for i, m in enumerate(vec.ci_mps):
                items.append((f'{a.label}/{lab}/z{i}', m, dict(kind='response', component=i, source=str(src),
                                                             stored_relative_residual=meta.get('stored_relative_residual'),
                                                             archive_sha256=meta.get('archive_sha256'),
                                                             stored_bond_dim=int(m.info.bond_dim))))
        save()
        for name, mps, info in items:
            t0 = time.monotonic()
            try:
                norm2 = float(obj._mps_overlap(mps, mps))
                with obj._use_su2_frame():
                    alg = import_native_private(obj, mps)
                info['imported_max_bond'] = int(max_bond(alg))
                spec = bond_spectra(alg)
                del alg
                rows = summarize(spec)
                n2 = np.array([r_['norm2'] for r_ in rows])
                info.update(norm2_native=norm2, norm2_from_spectrum=rows[0]['norm2'],
                            norm2_bond_spread_rel=float((n2.max() - n2.min()) / max(abs(norm2), 1e-300)),
                            bonds=rows, wall_s=time.monotonic() - t0, n_sites=len(spec) + 1)
                key = name.replace('/', '__')
                for b, (s, tw) in enumerate(spec):
                    arrays[f'{key}__b{b:02d}__sigma'] = s
                    arrays[f'{key}__b{b:02d}__twos'] = tw
                R['items'][name] = info
                mid = rows[len(rows) // 2]
                C.log(f"{name}: bond {mid['bond']} multiplets={mid['n_multiplets']} eps(256)={mid['eps_at_k']['256']:.3e} "
                      f"k(1e-8)={mid['k_for_eps']['1e-08']} S={mid['entropy_vN']:.4f} wall={info['wall_s']:.1f}s")
            except Exception as exc:
                R['errors'][name] = repr(exc)
                R.setdefault('tracebacks', {})[name] = traceback.format_exc()
                C.log('FAILED', name, repr(exc))
            save()
        R['complete'] = True
    except Exception as exc:
        R.update(error=repr(exc), traceback=traceback.format_exc())
        C.log('FAILED', repr(exc))
    finally:
        R['total_wall_s'] = meter.elapsed()
        save()
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
    return 0 if R['complete'] and not R['errors'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
