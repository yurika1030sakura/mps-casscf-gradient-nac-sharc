#!/usr/bin/env python
"""Assemble a derivative from saved MPS response iterate(s) -- no residual gate.

For every --source (a directory holding finalresp.npz + response_mps.tar.gz:
any checkpoints/iteration_*, checkpoints/event_*, a terminal response dir, or a
prod_driver checkpoint) this tool

  1. loads the vector into a response operator built on the restored reference
     (same response bond dimension as the saved run),
  2. assembles the Lagrange gradient / NAC / excited-state gradient with the
     engine's assemble_grad_nac_from_mps_responses and saves it immediately,
  3. recomputes the true relative residual ONCE (one full operator
     application; skipped with --no-residual; exact r=1 for a zero vector),
  4. writes <out>/<label>/derivative.npz + derivative.json (residuals, timings,
     peak RSS, engine commit, input paths and hashes).

It never refuses because a residual is large.  Several sources share one
reference restore, one response operator and one RHS build.

Example:
  python assemble_saved.py --reference REF --quantity gradient --state 0 \
      --response-m 2048 --source A --source B --out OUT
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--reference', required=True, type=Path)
    p.add_argument('--source', action='append', required=True, type=Path)
    p.add_argument('--label', action='append', default=None,
                   help='output label per source (default: derived from path)')
    p.add_argument('--quantity', choices=['gradient', 'nac'], required=True)
    p.add_argument('--state', type=int, default=0)
    p.add_argument('--pair', type=int, nargs=2, default=[0, 1])
    p.add_argument('--response-m', type=int, required=True, help='response bond dimension of the saved run')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--threads', type=int, default=None)
    p.add_argument('--stack-mb', type=int, default=16000)
    p.add_argument('--min-scratch-gib', type=float, default=20.0)
    p.add_argument('--no-residual', action='store_true', help='assemble only (no operator application)')
    p.add_argument('--addition', choices=['svd_round', 'native'], default='svd_round',
                   help='MPS addition used inside the residual reapplication')
    p.add_argument('--residual-tol', type=float, default=1e-5, help='label stored in the certificate only')
    p.add_argument('--direct-sum-max-bytes', type=int, default=2 ** 33)
    p.add_argument('--target-npz', type=Path, default=None)
    p.add_argument('--target-key', default=None)
    p.add_argument('--block2-mkl-threads', type=int, default=1)
    p.add_argument('--no-clean-scratch', dest='clean_scratch', action='store_false',
                   help='keep transient native files between residual re-applications')
    p.add_argument('--engine', type=Path, default=C.ENGINE)
    return p.parse_args()


def default_label(src: Path):
    parts = src.resolve().parts
    tail = [x for x in parts[-3:] if x not in ('checkpoints', 'case', 'numerical')]
    return '__'.join(tail[-2:])


def main():
    a = parse()
    a.out.mkdir(parents=True, exist_ok=True)
    labels = a.label or [default_label(s) for s in a.source]
    if len(labels) != len(a.source) or len(set(labels)) != len(labels):
        raise SystemExit('labels must be unique, one per source')
    pair = tuple(a.pair) if a.quantity == 'nac' else None
    state = None if a.quantity == 'nac' else a.state
    threads = C.thread_count(a.threads)
    stop = C.StopFlag()
    meter = C.Meter()
    summary = dict(tool='assemble_saved.py', argv=sys.argv, quantity=a.quantity, state=state, pair=pair,
                   response_M=a.response_m, reference=str(a.reference), threads=threads,
                   policy='No residual gate: derivative always assembled and saved; residual measured once and reported.',
                   sources=[], stages={}, complete=False)
    sfile = a.out / 'summary.json'
    scratch_top = None

    def save():
        summary['meter'] = meter.snap(since_last=False)
        C.write_json(sfile, summary)
    try:
        C.import_engine(a.engine)
        C.patch_block2_mkl_threads(a.block2_mkl_threads)
        summary['engine'] = C.engine_identity(a.engine)
        summary['runtime'] = C.runtime_identity()
        scratch_top, summary['scratch'] = C.make_scratch(a.min_scratch_gib, prefix='jpca-asm-')
        native = scratch_top / 'mps'
        meter.scratch = scratch_top
        save()
        from pyscf import lib
        lib.num_threads(threads)
        with C.timed(summary['stages'], 'reference_restore'):
            mol, mc, sol, identity = C.restore_reference(a.reference, native, threads, a.stack_mb)
        summary['reference_identity'] = identity
        summary['reference_sha256'] = {n: C.sha256(a.reference / n) for n in
                                       ['reference.npz', 'reference_mps.tar.gz', 'result.json']}
        with C.timed(summary['stages'], 'response_setup'):
            obj = C.make_response(mc, sol, a.response_m, addition=a.addition,
                                  direct_sum_max_bytes=a.direct_sum_max_bytes,
                                  svd_diag_dir=a.out / 'svd_diagnostics')
        summary['threading'] = C.threading_report()
        target = None
        if a.target_npz is not None:
            target, tcoords = C.load_target(a.target_npz, a.target_key)
            summary['target'] = dict(path=str(a.target_npz), key=a.target_key, sha256=C.sha256(a.target_npz),
                                     coords_max_diff=None if tcoords is None else
                                     float(np.max(np.abs(tcoords - mol.atom_coords()))))
        save()
        rhs = None
        # ---------------- phase 1: load + assemble + save every source ----------------
        loaded = []
        for k, (src, label) in enumerate(zip(a.source, labels)):
            d = a.out / label
            d.mkdir(parents=True, exist_ok=True)
            rec = dict(label=label, source=str(src), quantity=a.quantity, state=state, pair=pair,
                       response_M=a.response_m, stages={}, engine_commit=summary['engine'].get('commit'),
                       reference=str(a.reference), job=summary['runtime'].get('slurm_job_id'))
            summary['sources'].append(rec)
            rfile = d / 'derivative.json'
            vec = None
            try:
                C.log(f'[{label}] loading {src}')
                with C.timed(rec['stages'], 'load'):
                    vec, meta = C.load_saved_response(obj, src, native, label=f'SRC{k}')
                rec['input'] = meta
                if meta.get('stored_response_M') not in (None, a.response_m):
                    rec['warning_response_M'] = f"saved run used response_M={meta.get('stored_response_M')}"
                C.write_json(rfile, rec)
                with C.timed(rec['stages'], 'zero_check'):
                    rec['zero_vector'] = C.vector_is_zero(obj, vec)
                C.log(f"[{label}] assembling (zero_vector={rec['zero_vector']}, stored r={meta.get('stored_relative_residual')})")
                with C.timed(rec['stages'], 'assembly'):
                    value = C.assemble(mc, obj, vec, a.quantity, state, pair)
                rec['derivative'] = C.save_derivative(d / 'derivative.npz', value, mol, a.quantity, state, pair)
                rec['derivative_finite'] = bool(np.isfinite(value).all())
                if target is not None:
                    rec['comparison_to_target'] = C.compare_to_target(value, target, a.quantity)
                rec['peak_rss_gib_after_assembly'] = C.peak_rss_gib()
                C.log(f'[{label}] derivative saved; |g|={np.linalg.norm(value):.6e}'
                      + (f" cmp={rec['comparison_to_target']}" if target is not None else ''))
            except Exception as exc:
                rec.update(assembly_error=repr(exc), traceback=traceback.format_exc())
                C.log(f'[{label}] assembly FAILED: {exc!r}')
            finally:
                rec['scratch_after_assembly'] = meter.snap()
                C.write_json(rfile, rec)
                save()
            loaded.append((rec, vec, rfile))
            if stop:
                summary['stopped_by_signal'] = stop.signal
                break
        # ---------------- phase 2: one fresh residual per source ----------------
        keep_files = None
        for rec, vec, rfile in loaded:
            if stop:
                summary['stopped_by_signal'] = stop.signal
                break
            label = rec['label']
            try:
                if vec is None:
                    rec['residual'] = dict(measured=False, reason='vector not loaded')
                elif a.no_residual:
                    rec['residual'] = dict(measured=False, reason='--no-residual')
                elif rec.get('zero_vector'):
                    rec['residual'] = dict(measured=True, true_residual_relative=1.0,
                                           method='exact: zero response vector, b - A*0 = b')
                else:
                    if rhs is None:
                        with C.timed(summary['stages'], 'rhs_build'):
                            obj._build_eris_cache()
                            obj._build_hcc_state_cache()
                            rhs = C.build_rhs(obj, a.quantity, a.state, a.pair)
                        keep_files = set(p.name for p in native.iterdir())
                    with C.timed(rec['stages'], 'residual_reapplication'):
                        cert = C.measure_residual(obj, vec, rhs, a.quantity, a.state, a.pair, tol=a.residual_tol)
                    rec['residual'] = dict(measured=True, method='one fresh full-operator application '
                                           '(certify_response, exact_normalized direction, direct-sum norm)',
                                           addition=a.addition,
                                           true_residual_relative=cert['true_residual_relative'],
                                           true_residual_norm=cert['true_residual_norm'],
                                           rhs_norm=cert['rhs_norm'],
                                           root_projector_leakage=cert['root_projector_leakage'],
                                           response_bond_dim=cert['response_bond_dim'],
                                           certificate=cert)
                    C.log(f"[{label}] recomputed r={cert['true_residual_relative']:.4e} "
                          f"(stored {rec.get('input', {}).get('stored_relative_residual')})")
                rec['complete'] = 'derivative' in rec
            except Exception as exc:
                rec.update(complete='derivative' in rec, residual_error=repr(exc),
                           residual_traceback=traceback.format_exc())
                C.log(f'[{label}] residual FAILED (derivative kept): {exc!r}')
            finally:
                rec['scratch_after_residual'] = meter.snap()
                if keep_files is not None and a.clean_scratch:
                    rec['scratch_cleanup'] = C.clean_transient_files(obj, native, keep_files,
                                                                     [v for _, v, _ in loaded if v is not None] + [rhs])
                rec['peak_rss_gib'] = C.peak_rss_gib()
                C.write_json(rfile, rec)
                save()
        try:
            summary['engine_timing'] = obj.timing.to_dict()
        except Exception:
            pass
        summary['complete'] = all(r.get('complete') for r in summary['sources'])
        summary['n_derivatives'] = sum('derivative' in r for r in summary['sources'])
    except Exception as exc:
        summary.update(error=repr(exc), traceback=traceback.format_exc())
        C.log('FAILED', repr(exc))
    finally:
        summary['peak_rss_gib'] = C.peak_rss_gib()
        save()
        if scratch_top is not None:
            shutil.rmtree(scratch_top, ignore_errors=True)
            summary['scratch_removed'] = True
            save()
    any_derivative = any('derivative' in r for r in summary['sources'])
    return 0 if any_derivative else 1


if __name__ == '__main__':
    raise SystemExit(main())
