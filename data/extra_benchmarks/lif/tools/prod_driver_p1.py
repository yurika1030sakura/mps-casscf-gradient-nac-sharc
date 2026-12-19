#!/usr/bin/env python
"""Production MPS response + derivative driver (gradient, NAC, excited-state gradient).

P1/P2 COPY (runs/p1p2_20261211/tools/prod_driver_p1.py) of tools/prod_driver.py (sha256 in
SNAPSHOT_PROVENANCE.json).  Only change: optional stall stop (--stall-window K --stall-factor F):
after iteration n > K, stop with stop_reason "stalled" when the best true relative residual has
improved by less than a factor F over the last K iterations.  Used for response bond dimensions
M_z that cannot reach the tolerance (residual floor set by the M_z truncation); the derivative is
assembled and saved exactly as for every other stop.  Default K=0 = original behaviour.
Second change (runtime patch, engine files untouched; only when M_z < the reference MPS bond dimension):
the engine's post-fit compress_mps of sigma = O|Psi_I> fits is skipped (patch_sigma_post_compression).
With M_z < M that compression moves the canonical centre of the SVD-refine seed of the shifted reference
residual to the right end ('LLLS'), and refine_sigma's align_mps_center (pyblock2 0.5.3) then loops forever
(reproduced on C4, smoke/v2/diag2).  The fit itself already uses bra bond dimension M_z, so the skipped
compression only re-canonicalises; with M_z >= M the compression is never triggered (no change).

Policy: accept derivatives by accuracy, not by a residual gate.
  * configurable relative tolerance (default 1e-5), response bond dimension
    M_z, iteration cap, optional warm start from any saved response;
  * NO same-M / higher-M audits;
  * every retained iterate is checkpointed (finalresp.npz + MPS tarball);
  * the derivative is ALWAYS assembled and saved at the end (converged,
    iteration cap, walltime, signal, scratch reserve or solver error), and
    optionally at every retained iterate (--assemble-every);
  * per-iteration wall time, CPU efficiency, RSS / peak RSS, scratch use and
    true residual are written to iterations.jsonl.

Solver: the engine's flexible right-preconditioned FGMRES
(flexible_response.solve_response_flexible) with its block-factorisation
preconditioner, exact-normalised residual directions and SVD-rounded MPS
addition (the validated C16 lineage settings).  Cost options:
  * the solver's redundant final re-application of an already-measured vector
    is skipped (use --final-reapply to keep it);
  * --check-every k measures the true residual only every k iterations (and
    automatically when the projected residual drops below tol).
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


class StopSolve(Exception):
    pass


def patch_sigma_post_compression(obj):
    """Skip the post-fit compress_mps of O|MPS> fits when M_z < the reference bond dimension (see module doc)."""
    states = getattr(obj, '_state_mps', None) or getattr(obj, '_mps_states')
    m_state = max(int(m.info.bond_dim) for m in states)
    mz = int(obj._m_compress)
    info = dict(name='sigma_fit_without_post_compression', active=mz < m_state, response_M=mz, state_M_nominal=m_state,
                calls=0, tags=[])
    if mz >= m_state:
        return info
    from single_site_sigma import single_site_sigma_mps_native

    def sigma(mpo, mps, tag):
        fit_options = {}
        if getattr(obj, '_mps_fit_rank_policy', 'input') == 'response':
            fit_options['bra_bond_dim'] = obj._m_compress
        with obj._use_su2_frame():
            sig, _ = single_site_sigma_mps_native(obj._driver_su2, mpo, mps, out_tag=tag, n_sweeps=obj._mps_fit_sweeps,
                                                  tol=obj._mps_fit_tol, M_compress=None,
                                                  cutoff=getattr(obj, '_mps_fit_cutoff', 0.0), iprint=0, **fit_options)
        info['calls'] += 1
        if len(info['tags']) < 20:
            info['tags'].append(str(tag))
        return sig
    obj._sigma_mps = sigma
    return info


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--reference', required=True, type=Path)
    p.add_argument('--quantity', choices=['gradient', 'nac'], required=True)
    p.add_argument('--state', type=int, default=0)
    p.add_argument('--pair', type=int, nargs=2, default=[0, 1])
    p.add_argument('--mz', type=int, required=True, help='response bond dimension M_z')
    p.add_argument('--inner-rank', type=int, default=None, help='CI-inverse rank of the preconditioner (default M_z/2)')
    p.add_argument('--tol', type=float, default=1e-5, help='relative true-residual tolerance')
    p.add_argument('--max-iter', type=int, default=8)
    p.add_argument('--restart', type=int, default=8)
    p.add_argument('--check-every', type=int, default=1)
    p.add_argument('--ci-max-iter', type=int, default=8)
    p.add_argument('--ci-rtol', type=float, default=0.05)
    p.add_argument('--addition', choices=['svd_round', 'native'], default='svd_round')
    p.add_argument('--warm-start', type=Path, default=None, help='saved response dir (finalresp.npz + response_mps.tar.gz)')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--threads', type=int, default=None)
    p.add_argument('--stack-mb', type=int, default=16000)
    p.add_argument('--min-scratch-gib', type=float, default=20.0)
    p.add_argument('--scratch-reserve-gib', type=float, default=10.0,
                   help='stop iterating (and assemble) when node-local free space drops below this')
    p.add_argument('--walltime-s', type=float, default=None,
                   help='job wall limit; the driver stops early enough to assemble and archive')
    p.add_argument('--assembly-estimate-s', type=float, default=600.0)
    p.add_argument('--assemble-every', action='store_true', help='assemble + save the derivative at every retained iterate')
    p.add_argument('--deriv-tol', type=float, default=None,
                   help='with --assemble-every: also stop when max|g_k - g_(k-1)| < deriv-tol (derivative converged)')
    p.add_argument('--keep-checkpoints', choices=['all', 'last', 'none'], default='all')
    p.add_argument('--final-reapply', action='store_true', help="keep the engine's final re-measurement of the returned vector")
    p.add_argument('--direct-sum-max-bytes', type=int, default=2 ** 33)
    p.add_argument('--target-npz', type=Path, default=None)
    p.add_argument('--target-key', default=None)
    p.add_argument('--block2-mkl-threads', type=int, default=1)
    p.add_argument('--engine', type=Path, default=C.ENGINE)
    p.add_argument('--stall-window', type=int, default=0,
                   help='stop (stalled) if the best true residual improved < --stall-factor over this many iterations (0 = off)')
    p.add_argument('--stall-factor', type=float, default=2.0)
    return p.parse_args()


def main():
    a = parse()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'checkpoints').mkdir(exist_ok=True)
    (a.out / 'derivatives').mkdir(exist_ok=True)
    pair = tuple(a.pair) if a.quantity == 'nac' else None
    state = None if a.quantity == 'nac' else a.state
    inner = a.inner_rank or max(1, a.mz // 2)
    threads = C.thread_count(a.threads)
    stop = C.StopFlag()
    meter = C.Meter()
    R = dict(tool='prod_driver_p1.py', stall_window=a.stall_window, stall_factor=a.stall_factor, argv=sys.argv, quantity=a.quantity, state=state, pair=pair,
             reference=str(a.reference), response_M=a.mz, inner_rank=inner, tol=a.tol, max_iter=a.max_iter,
             restart=a.restart, check_every=a.check_every, addition=a.addition, threads=threads,
             warm_start=str(a.warm_start) if a.warm_start else None,
             policy='No same-M/higher-M audits; derivative always assembled and saved; every residual reported.',
             stages={}, operator_counts={}, complete=False, stop_reason=None, checkpoints=[])
    rfile = a.out / 'result.json'
    itfile = a.out / 'iterations.jsonl'
    scratch_top = None
    S = dict(best=None, best_cert=None, best_iter=None, seen=0, max_iter_wall=0.0, last_ckpt=None,
             assembled={}, assembly_wall=[], best_key=None)

    def save():
        R['meter'] = meter.snap(since_last=False)
        C.write_json(rfile, R)

    try:
        C.import_engine(a.engine)
        C.patch_block2_mkl_threads(a.block2_mkl_threads)
        R['engine'] = C.engine_identity(a.engine)
        R['runtime'] = C.runtime_identity()
        scratch_top, R['scratch'] = C.make_scratch(a.min_scratch_gib, prefix='jpca-prod-')
        native = scratch_top / 'mps'
        meter.scratch = scratch_top
        save()
        from pyscf import lib
        lib.num_threads(threads)
        with C.timed(R['stages'], 'reference_restore'):
            mol, mc, sol, identity = C.restore_reference(a.reference, native, threads, a.stack_mb)
        R['reference_identity'] = identity
        R['reference_sha256'] = {n: C.sha256(a.reference / n) for n in ['reference.npz', 'reference_mps.tar.gz', 'result.json']}
        with C.timed(R['stages'], 'response_setup'):
            obj = C.make_response(mc, sol, a.mz, addition=a.addition, direct_sum_max_bytes=a.direct_sum_max_bytes,
                                  svd_diag_dir=a.out / 'svd_diagnostics')
            R['runtime_patch'] = patch_sigma_post_compression(obj)
        R['threading'] = C.threading_report()
        target = None
        if a.target_npz is not None:
            target, tcoords = C.load_target(a.target_npz, a.target_key)
            R['target'] = dict(path=str(a.target_npz), key=a.target_key, sha256=C.sha256(a.target_npz),
                               coords_max_diff=None if tcoords is None else float(np.max(np.abs(tcoords - mol.atom_coords()))))
        # read-only instrumentation of operator cost
        import flexible_response
        C.wrap_method(obj, 'matvec_mps', R['operator_counts'], 'matvec_mps (all full operator applications)')
        _orig_cert = flexible_response.certify_response

        def cert_wrapper(*args, **kwargs):
            with C.timed(R['operator_counts'], 'certify_response (true-residual measurements, incl. their matvec)'):
                return _orig_cert(*args, **kwargs)
        flexible_response.certify_response = cert_wrapper
        initial = None
        if a.warm_start is not None:
            with C.timed(R['stages'], 'warm_start_load'):
                initial, R['warm_start_meta'] = C.load_saved_response(obj, a.warm_start, native, label='WARM')
        save()

        def do_assembly(vec, tag, iteration, cert):
            t0 = time.monotonic()
            with C.timed(R['stages'], 'derivative_assembly'):
                value = C.assemble(mc, obj, vec, a.quantity, state, pair)
            S['assembly_wall'].append(time.monotonic() - t0)
            path = a.out / 'derivatives' / f'{tag}.npz'
            rec = C.save_derivative(path, value, mol, a.quantity, state, pair)
            rec.update(iteration=iteration, label=tag, response_M=a.mz, quantity=a.quantity, state=state, pair=pair,
                       true_residual_relative=None if cert is None else cert.get('true_residual_relative'),
                       root_projector_leakage=None if cert is None else cert.get('root_projector_leakage'),
                       assembly_wall_s=S['assembly_wall'][-1], wall_since_start_s=meter.elapsed(),
                       reference=str(a.reference), engine_commit=R['engine'].get('commit'),
                       job=R['runtime'].get('slurm_job_id'))
            if target is not None:
                rec['comparison_to_target'] = C.compare_to_target(value, target, a.quantity)
            C.write_json(path.with_suffix('.json'), rec)
            return value, rec

        def checkpoint(vec, iteration, cert):
            if a.keep_checkpoints == 'none':
                return None
            dest = a.out / 'checkpoints' / f'iter_{iteration:03d}'
            with C.timed(R['stages'], 'checkpoint_io'):
                info = C.save_response(obj, vec, dest, native, extra=dict(
                    iteration=iteration, certificate=cert, quantity=a.quantity, state=state, pair=pair,
                    response_M=a.mz, reference=str(a.reference), engine_commit=R['engine'].get('commit')))
            if a.keep_checkpoints == 'last' and S['last_ckpt'] is not None:
                shutil.rmtree(S['last_ckpt'], ignore_errors=True)
            S['last_ckpt'] = dest
            R['checkpoints'].append(dict(iteration=iteration, **info))
            return info

        def progress(record, vector):
            hist = record.get('history', [])
            n = int(record.get('iterations', 0))
            cert = record.get('current_certificate') or {}
            new_rows = hist[S['seen']:]
            S['seen'] = len(hist)
            changed = vector is not S['best']
            S['best'], S['best_cert'] = vector, cert
            if changed:
                S['best_iter'] = n
            R['solver_record'] = {k: v for k, v in record.items() if k != 'history'}
            R['solver_history'] = hist
            if not new_rows and S.get('initial_logged') and n == S.get('last_n'):
                return  # solver's own terminal publish (complete=True); nothing new
            S['last_n'] = n
            snap = meter.snap()
            for row in new_rows:
                S['max_iter_wall'] = max(S['max_iter_wall'], float(row.get('wall_s') or 0.0))
            row = dict(iteration=n, wall_since_start_s=snap['wall_s'],
                       iteration_wall_s=(new_rows[-1].get('wall_s') if new_rows else None),
                       projected_relative=(new_rows[-1].get('projected_relative') if new_rows else None),
                       checked=(new_rows[-1].get('checked') if new_rows else True),
                       retained=(new_rows[-1].get('retained') if new_rows else None),
                       best_true_residual_relative=cert.get('true_residual_relative'),
                       best_from_iteration=S['best_iter'],
                       checked_true_residual_relative=(new_rows[-1].get('certificate', {}).get('true_residual_relative')
                                                       if new_rows and new_rows[-1].get('checked') else
                                                       (cert.get('true_residual_relative') if n == 0 else None)),
                       root_projector_leakage=cert.get('root_projector_leakage'),
                       response_bond_dim=cert.get('response_bond_dim'),
                       **{k: v for k, v in snap.items() if k != 'wall_s'})
            if n == 0:
                S['initial_logged'] = True
                R['initial_certificate'] = cert
            ckey = (S['best_iter'], cert.get('true_residual_relative'))
            new_best = (n == 0 and a.warm_start is not None) or (n > 0 and changed)
            if new_best and n > 0:
                info = checkpoint(vector, n, cert)
                row['checkpoint'] = None if info is None else info['path']
            if new_best and a.assemble_every:
                value, drec = do_assembly(vector, f'iter_{n:03d}', n, cert)
                if S.get('last_value') is not None:
                    drec['change_vs_previous_iterate_max_abs'] = float(np.max(np.abs(value - S['last_value'])))
                    row['derivative_change_max_abs'] = drec['change_vs_previous_iterate_max_abs']
                    C.write_json(Path(drec['path']).with_suffix('.json'), drec)
                S['last_value'] = value
                S['assembled'][ckey] = drec
                row['derivative'] = drec['path']
                row['assembly_wall_s'] = drec['assembly_wall_s']
                if 'comparison_to_target' in drec:
                    row['comparison_to_target'] = drec['comparison_to_target']
            C.append_jsonl(itfile, row)
            C.log(f"iter {n}: best r={cert.get('true_residual_relative')} projected={row['projected_relative']} "
                  f"retained={row['retained']} iter_wall={row['iteration_wall_s']} rss={row['rss_gib']:.1f}G "
                  f"peak={row['peak_rss_gib']:.1f}G cores={row.get('interval_effective_cores', 0):.1f}"
                  + (f" err={row['comparison_to_target']}" if 'comparison_to_target' in row else ''))
            save()
            # ---- stopping decisions (never a gate on the derivative) ----
            if cert.get('converged') and not a.final_reapply:
                raise StopSolve('converged')
            if n >= a.max_iter and not a.final_reapply:
                raise StopSolve('max_iter')
            if n > 0 and cert.get('true_residual_relative') is not None:
                S.setdefault('rhist', {})[n] = float(cert['true_residual_relative'])
            if a.stall_window > 0 and n > a.stall_window:
                rh = S.get('rhist', {})
                if n in rh and (n - a.stall_window) in rh and \
                        rh[n] > rh[n - a.stall_window] / a.stall_factor and not cert.get('converged'):
                    R['stall'] = dict(iteration=n, r_now=rh[n], r_before=rh[n - a.stall_window],
                                      window=a.stall_window, factor=a.stall_factor)
                    raise StopSolve('stalled')
            if a.deriv_tol is not None and row.get('derivative_change_max_abs') is not None \
                    and row['derivative_change_max_abs'] < a.deriv_tol:
                raise StopSolve('derivative_converged')
            if stop:
                raise StopSolve(f'signal_{stop.signal}')
            free = snap.get('scratch_free_gib')
            if free is not None and free < a.scratch_reserve_gib:
                raise StopSolve('scratch_reserve')
            if a.walltime_s:
                est_asm = max(S['assembly_wall'] or [a.assembly_estimate_s])
                est_iter = 1.25 * S['max_iter_wall'] if S['max_iter_wall'] else 0.0
                if meter.elapsed() + est_iter + est_asm + 600.0 > a.walltime_s:
                    raise StopSolve('walltime')

        from flexible_response import solve_response_flexible
        R['solver_options'] = dict(tol=a.tol, max_iter=a.max_iter, restart=a.restart, check_every=a.check_every,
                                   inner_rank=inner, ci_max_iter=a.ci_max_iter, ci_rtol=a.ci_rtol,
                                   ci_inner_solver='multiply', orbital_solver='dense',
                                   residual_direction='exact_normalized', exact_import_validation=True,
                                   precondition='engine block_factorization')
        t0 = time.monotonic()
        try:
            with C.timed(R['stages'], 'response_solve'):
                best, cert = solve_response_flexible(
                    obj, state=None if a.quantity == 'nac' else a.state,
                    nac_pair=pair, tol=a.tol, max_iter=a.max_iter, restart=a.restart,
                    check_every=a.check_every, inner_rank=inner, ci_max_iter=a.ci_max_iter,
                    ci_rtol=a.ci_rtol, ci_inner_solver='multiply', orbital_solver='dense',
                    initial_vector=initial, progress=progress, verbose=True,
                    residual_direction='exact_normalized', exact_import_validation=True)
            S['best'], S['best_cert'] = best, cert.to_dict()
            R['stop_reason'] = R['solver_record'].get('stop_reason', 'solver_returned')
        except StopSolve as s:
            R['stop_reason'] = str(s)
        except Exception as exc:
            R['stop_reason'] = 'solver_error'
            R['solver_error'] = repr(exc)
            R['solver_traceback'] = traceback.format_exc()
            C.log('solver error (derivative will still be assembled from the best iterate):', repr(exc))
        R['solve_wall_s'] = time.monotonic() - t0
        R['final_certificate'] = S['best_cert']
        R['final_true_residual_relative'] = (S['best_cert'] or {}).get('true_residual_relative')
        R['iterations'] = (R.get('solver_record') or {}).get('iterations')
        R['preconditioner'] = (R.get('solver_record') or {}).get('preconditioner')
        save()
        # ---- always assemble and save the final derivative ----
        if S['best'] is None:
            R['final_derivative'] = None
            R['final_derivative_note'] = 'solver failed before the first measured iterate'
        else:
            ckey = (S['best_iter'], (S['best_cert'] or {}).get('true_residual_relative'))
            if ckey in S['assembled']:
                drec = S['assembled'][ckey]
                shutil.copyfile(drec['path'], a.out / 'derivative.npz')
                C.write_json(a.out / 'derivative.json', dict(drec, path=str(a.out / 'derivative.npz'),
                                                             reused_from=drec['path']))
                R['final_derivative'] = dict(drec, reused=True)
            else:
                if S['best_iter'] and (not R['checkpoints'] or R['checkpoints'][-1]['iteration'] != S['best_iter']):
                    try:
                        checkpoint(S['best'], S['best_iter'], S['best_cert'])
                    except Exception as exc:
                        R['final_checkpoint_error'] = repr(exc)
                try:
                    _, drec = do_assembly(S['best'], 'final', S['best_iter'], S['best_cert'])
                except Exception as exc:
                    R['live_assembly_error'] = repr(exc)
                    C.log('live assembly failed; reloading last checkpoint:', repr(exc))
                    vec, _ = C.load_saved_response(obj, S['last_ckpt'], native, label='RELOAD')
                    _, drec = do_assembly(vec, 'final', S['best_iter'], S['best_cert'])
                shutil.copyfile(drec['path'], a.out / 'derivative.npz')
                C.write_json(a.out / 'derivative.json', dict(drec, path=str(a.out / 'derivative.npz')))
                R['final_derivative'] = drec
            C.log(f"final derivative saved (iteration {S['best_iter']}, r={R['final_true_residual_relative']}, "
                  f"stop={R['stop_reason']})")
        try:
            R['engine_timing'] = obj.timing.to_dict()
        except Exception:
            pass
        R['converged_to_tol'] = bool((S['best_cert'] or {}).get('converged'))
        R['complete'] = R.get('final_derivative') is not None
    except Exception as exc:
        R.update(error=repr(exc), traceback=traceback.format_exc())
        C.log('FAILED', repr(exc))
    finally:
        R['peak_rss_gib'] = C.peak_rss_gib()
        R['total_wall_s'] = meter.elapsed()
        save()
        if scratch_top is not None:
            shutil.rmtree(scratch_top, ignore_errors=True)
            R['scratch_removed'] = True
            save()
    return 0 if R.get('complete') else 1


if __name__ == '__main__':
    raise SystemExit(main())
