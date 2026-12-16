"""Experimental flexible right-preconditioned coupled MPS response.

The approximate CI inverse is a preconditioner, not part of the outer
operator. The latter always uses the requested response rank. This applies
Saad's FGMRES construction (doi:10.1137/0914028); compressed MPS arithmetic
does not inherit an exact-arithmetic convergence guarantee. Every retained
candidate and the returned vector receive the existing full certificate.
"""
from __future__ import annotations

import time
import numpy as np

from certified_response import certify_response
from cp_dmrg_response_mps_krylov import MPSKrylovVector
from sweep_coupled_response import _ci_block_inverse_at_rank
from adaptive_response import _finite_diagnostic


def _positive_int(name, value):
    if isinstance(value, bool) or int(value) != value or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def block_preconditioner(obj, *, inner_rank, ci_max_iter=8, ci_rtol=.05,
                         ci_inner_solver='cr', orbital_solver='dense',
                         orbital_rtol=1e-4, orbital_krylov_dim=32):
    """One approximate block-factorization application per outer iteration.

    k0 = Hoo^-1 vo; c = Hcc^-1(vc - Hco k0);
    k = Hoo^-1(vo - Hoc c). No orbital Schur solve is nested inside this
    operation. A regularized dense orbital pseudoinverse (default) or a bounded
    matrix-free orbital solve, together with bounded CI solves, is deliberately
    inexact. Only the full response determines acceptance.
    """
    inner_rank = _positive_int('inner_rank', inner_rank)
    ci_max_iter = _positive_int('ci_max_iter', ci_max_iter)
    if not np.isfinite(ci_rtol) or not 0 < ci_rtol < 1:
        raise ValueError('ci_rtol must lie between zero and one')
    if ci_inner_solver not in {'cr', 'cr_reliable', 'multiply'}:
        raise ValueError('ci_inner_solver must be cr, cr_reliable or multiply')
    if orbital_solver not in {'dense','matrix_free'}:
        raise ValueError('orbital_solver must be dense or matrix_free')
    outer_rank = _positive_int('response rank', obj._m_compress)
    if inner_rank > outer_rank:
        raise ValueError('Inner rank exceeds outer rank')
    obj._build_eris_cache()
    obj._build_hcc_state_cache()
    pack, unpack = obj.mc.pack_uniq_var, obj.mc.unpack_uniq_var
    n = pack(np.zeros((obj.nmo, obj.nmo))).size
    started = time.monotonic()
    if orbital_solver=='dense':
        hoo = np.empty((n, n))
        for j in range(n):
            v = np.zeros(n); v[j] = 1.
            hoo[:, j] = pack(obj._canonical_kappa(obj.H_OO_apply(unpack(v))))
        eig, vec = np.linalg.eigh((hoo + hoo.T) * .5)
        scale = max(1., float(np.max(np.abs(eig)))) if n else 1.
        keep = np.abs(eig) > 1e-8 * scale
        inv = np.divide(1., eig, out=np.zeros_like(eig), where=keep)
        orbital_rank=int(np.count_nonzero(keep))
        orbital_meta={'kind':'regularized_dense_pseudoinverse'}
        def orbital(v):
            return obj._canonical_kappa(unpack(vec @ (inv * (vec.T @ pack(v)))))
    else:
        from orbital_preconditioner import orbital_inverse
        orbital,orbital_meta,_=orbital_inverse(obj,rtol=orbital_rtol,
            krylov_dim=orbital_krylov_dim,cycles=1)
        orbital_rank=None  # No eigenspectrum/rank determination is performed.
    metadata = dict(kind='block_factorization', inner_rank=inner_rank,
                    ci_max_iter=ci_max_iter if ci_inner_solver!='multiply' else None,
                    ci_rtol=float(ci_rtol) if ci_inner_solver!='multiply' else None,
                    ci_inner_solver=ci_inner_solver,
                    ci_sweeps=2 if ci_inner_solver=='multiply' else None,
                    ci_local_threshold=1e-12 if ci_inner_solver=='multiply' else None,
                    orbital_dim=n, orbital_rank=orbital_rank,
                    orbital_solver=orbital_solver,orbital=orbital_meta,
                    setup_wall_s=time.monotonic()-started, calls=0,
                    application_wall_s=0., ci_stats={})

    def apply(v, iteration):
        if obj._m_compress != outer_rank:
            raise RuntimeError('Outer response rank changed')
        t0 = time.monotonic()
        k0 = orbital(v.kappa)
        # Couplings and the small CI RHS use the outer representation. Only
        # the inverse is cheaper; _ci_block_inverse_at_rank restores in finally.
        cross = obj.H_CO_apply_mps(k0)
        rhs = [obj._combine_mps([(1., a), (-1., b)],
                               tag=obj._new_tag(f'FLEX-PC-RHS{i}'))
               for i, (a, b) in enumerate(zip(v.ci_mps, cross))]
        ci = _ci_block_inverse_at_rank(
            obj, rhs, compression_rank=inner_rank,
            n_sweeps=2 if ci_inner_solver=='multiply' else 1, tol=1e-11,
            solver_type='MinRes', proj_weight=1e3, inner_solver=ci_inner_solver,
            thrds=[1e-12]*2 if ci_inner_solver=='multiply' else None,
            cr_rtol=ci_rtol, cr_max_iter=ci_max_iter, normalize_rhs=True,
            stats=metadata['ci_stats'])
        k = orbital(v.kappa - obj.H_OC_apply_mps(ci))
        metadata['calls'] += 1
        metadata['application_wall_s'] += time.monotonic()-t0
        return MPSKrylovVector(obj, k, ci, label=f'FLEX-PC{iteration}')

    return apply, metadata


def solve_response_flexible(obj, *, state=None, nac_pair=None, tol=1e-8,
                            max_iter=24, restart=8, check_every=4,
                            inner_rank=None, ci_max_iter=8, ci_rtol=.05,
                            ci_inner_solver='cr',
                            orbital_solver='dense', orbital_rtol=1e-4,
                            orbital_krylov_dim=32,
                            precondition=None, initial_vector=None,
                            progress=None, verbose=False,
                            residual_direction='fitted',
                            exact_import_validation=True):
    """Bounded experimental FGMRES; return the best vector and fresh certificate.

    precondition(v, iteration) may vary and need not be linear. It must restore
    obj._m_compress before returning. Actual preconditioned vectors are stored;
    the algorithm never applies a nonlinear preconditioner to their sum.
    Restarts use a freshly measured full defect. Progress contains failed
    candidates too. This API is opt-in and does not alter production defaults.
    """
    if (state is None) == (nac_pair is None):
        raise ValueError('Specify exactly one gradient state or NAC pair')
    if nac_pair is not None and (len(nac_pair) != 2 or nac_pair[0] == nac_pair[1]):
        raise ValueError('NAC requires two distinct states')
    states = [state] if nac_pair is None else list(nac_pair)
    if any(isinstance(s, bool) or int(s) != s or not 0 <= s < obj.nstates for s in states):
        raise ValueError('Response state outside reference roots')
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError('tol must be positive and finite')
    max_iter = _positive_int('max_iter', max_iter)
    restart = _positive_int('restart', restart)
    check_every = _positive_int('check_every', check_every)
    if ci_inner_solver not in {'cr', 'cr_reliable', 'multiply'}:
        raise ValueError('ci_inner_solver must be cr, cr_reliable or multiply')
    if orbital_solver not in {'dense','matrix_free'}:
        raise ValueError('orbital_solver must be dense or matrix_free')
    if residual_direction not in {'fitted', 'exact_normalized'}:
        raise ValueError('Unknown residual direction mode')
    outer_rank = _positive_int('response rank', obj._m_compress)
    if inner_rank is None:
        inner_rank = min(128, outer_rank)
    state = int(states[0])
    kind = 'grad' if nac_pair is None else 'nac'
    started = time.monotonic()
    obj._build_eris_cache()
    obj._build_hcc_state_cache()
    rhs = obj.build_rhs_mps(state) if kind == 'grad' else obj.build_rhs_nac_mps(nac_pair)
    rhs, _ = obj.project_vector_ci_mps(rhs, label='FLEX-RHS', mode='all')
    best = obj.zero_vector_mps('FLEX-ZERO') if initial_vector is None else initial_vector

    def measure(z, need_direction=True):
        if obj._m_compress != outer_rank:
            raise RuntimeError('Full response must use the original outer rank')
        measured = {}
        cert = certify_response(obj, z, state=state, rhs=rhs, project=False,
                                rhs_kind=kind, nac_pair=nac_pair, tol=tol,
                                solver='flexible_coupled',
                                residual_out=measured if need_direction else None,
                                residual_direction=residual_direction,
                                exact_import_validation=exact_import_validation)
        return cert, measured

    best_cert, defect = measure(best)
    if not np.isfinite(best_cert.true_residual_relative):
        raise ValueError('Nonfinite initial full response residual')
    record = dict(method='flexible_coupled', complete=False, outer_rank=outer_rank,
                  rhs_kind=kind, state=state,
                  nac_pair=None if nac_pair is None else list(nac_pair),
                  residual_direction=residual_direction,
                  exact_import_validation=bool(exact_import_validation),
                  max_iter=max_iter, restart=restart, check_every=check_every,
                  initial_certificate=best_cert.to_dict(), history=[],
                  iterations=0, cycles=0, stop_reason='iteration_budget')

    def publish():
        record['current_certificate'] = _finite_diagnostic(best_cert.to_dict())
        record['wall_s'] = time.monotonic()-started
        if progress is not None:
            progress(record, best)

    publish()
    if precondition is None and not best_cert.converged:
        precondition, meta = block_preconditioner(obj, inner_rank=inner_rank,
                                                  ci_max_iter=ci_max_iter, ci_rtol=ci_rtol,
                                                  ci_inner_solver=ci_inner_solver,
                                                  orbital_solver=orbital_solver,orbital_rtol=orbital_rtol,
                                                  orbital_krylov_dim=orbital_krylov_dim)
        record['preconditioner'] = meta
    elif precondition is not None:
        record['preconditioner'] = {'kind': 'supplied_callable'}
    n = 0
    while n < max_iter and not best_cert.converged:
        record['cycles'] += 1
        base = best
        beta = (float(defect['certified_norm']) if residual_direction == 'exact_normalized'
                else float(defect['vector'].norm()))
        if not np.isfinite(beta) or beta <= 0:
            record['stop_reason'] = 'invalid_defect'
            break
        count = min(restart, max_iter-n)
        q = ([defect['vector']] if residual_direction == 'exact_normalized' else
             [defect['vector'].scaled(1./beta, label='FLEX-Q0')])
        directions = []
        h = np.zeros((count+1, count))
        for j in range(count):
            t0 = time.monotonic()
            z = precondition(q[j], n)
            if obj._m_compress != outer_rank:
                raise RuntimeError('Preconditioner did not restore the outer rank')
            z, _ = obj.project_vector_ci_mps(z, label=f'FLEX-Z{n}', mode='all')
            directions.append(z)
            w = obj.matvec_mps(z)
            image_norm = float(w.norm())
            # Two modified Gram-Schmidt passes reduce loss of orthogonality.
            # Compression can still invalidate Arnoldi: only measure() accepts.
            for repeat in range(2):
                for i, v in enumerate(q):
                    a = float(v.inner(w))
                    if not np.isfinite(a):
                        raise ValueError('Nonfinite Arnoldi overlap')
                    h[i, j] += a
                    w = w.add_scaled(v, -a, label=f'FLEX-ORTH{n}-{repeat}-{i}')
            h[j+1, j] = float(w.norm())
            if not np.isfinite(image_norm) or not np.isfinite(h[j+1, j]):
                raise ValueError('Nonfinite Arnoldi norm')
            breakdown = h[j+1, j] <= 1e-12 * max(image_norm, np.finfo(float).tiny)
            b = np.zeros(j+2); b[0] = beta
            y = np.linalg.lstsq(h[:j+2, :j+1], b, rcond=None)[0]
            projected = float(np.linalg.norm(b - h[:j+2, :j+1] @ y))
            n += 1
            record['iterations'] = n
            row = dict(iteration=n, cycle=record['cycles'],
                       projected_relative=projected / max(best_cert.rhs_norm, 1e-300),
                       checked=False, retained=False, arnoldi_breakdown=bool(breakdown))
            record['history'].append(row)
            check = (n % check_every == 0 or j+1 == count or breakdown
                     or projected < tol*best_cert.rhs_norm)
            if check:
                correction = obj.vector_linear_combination(
                    [(float(a), v) for a, v in zip(y, directions)], label=f'FLEX-DELTA{n}')
                candidate = base.add_scaled(correction, 1., label=f'FLEX-CANDIDATE{n}')
                candidate, _ = obj.project_vector_ci_mps(candidate, label=f'FLEX-FINAL-P{n}', mode='all')
                cert, candidate_defect = measure(candidate)
                value, leakage = cert.true_residual_relative, cert.root_projector_leakage
                valid = (np.isfinite(value) and value >= 0 and leakage is not None
                         and np.isfinite(leakage) and leakage < 1e-6)
                retained = bool(valid and value < best_cert.true_residual_relative)
                row.update(checked=True, retained=retained, certificate=_finite_diagnostic(cert.to_dict()))
                if retained:
                    best, best_cert, defect = candidate, cert, candidate_defect
            row['wall_s'] = time.monotonic()-t0
            if verbose:
                print(f'[flexible] iteration {n}: projected={row["projected_relative"]:.3e}'
                      + (f' full={value:.3e}' if check else '')
                      + f' retained={row["retained"]}', flush=True)
            publish()
            if best_cert.converged:
                record['stop_reason'] = 'converged'
                break
            if breakdown or (check and projected < tol*best_cert.rhs_norm):
                # False projected convergence: discard this Arnoldi relation
                # and restart from the best independently measured defect.
                break
            if j+1 < count:
                q.append(w.scaled(1./h[j+1, j], label=f'FLEX-Q{n}'))
    # A retained scalar is not enough; reapply to the actual returned vector.
    best_cert, _ = measure(best, need_direction=False)
    record['complete'] = True
    record['accepted'] = bool(best_cert.converged)
    if best_cert.converged:
        record['stop_reason'] = 'converged'
    elif record['stop_reason'] == 'converged':
        record['stop_reason'] = 'final_reapplication_not_converged'
    publish()
    best_cert.wall_s = time.monotonic()-started
    # Snapshot before attaching history to avoid recursive certificates.
    best_cert.extra['flexible'] = record
    return best, best_cert
