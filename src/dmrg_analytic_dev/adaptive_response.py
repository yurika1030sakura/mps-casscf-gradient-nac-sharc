"""Adaptive normalized defect correction for a fixed MPS response equation.

Inner rank and accuracy change BETWEEN approximate correction solves. Each
Schur cycle uses fixed settings, and every candidate is checked with the
original full-rank operator and original physical RHS. This is an application
of inexact solves/iterative refinement, not a new derivative theory or a
guaranteed error bound for finite-M arithmetic.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time

import numpy as np

from certified_response import certify_response
from cp_dmrg_response_mps_krylov import MPSKrylovVector
from sweep_coupled_response import solve_state_sweep_schur


@dataclass(frozen=True)
class CorrectionStage:
    name: str
    inner_rank: int
    orbital_tol: float
    ci_rtol: float
    ci_max_iter: int
    orbital_max_iter: int
    attempts: int = 2

    def validate(self):
        for name in ['inner_rank', 'ci_max_iter', 'orbital_max_iter', 'attempts']:
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ['orbital_tol', 'ci_rtol']:
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 < value < 1:
                raise ValueError(f'{name} must lie between zero and one')


def default_stages(final_rank, first_rank=None):
    first = min(final_rank, 128) if first_rank is None else first_rank
    return [CorrectionStage('coarse', first, 1e-4, 1e-3, 25, 12),
            CorrectionStage('medium', min(final_rank, max(first, 256)), 1e-6, 1e-5, 60, 30),
            CorrectionStage('tight', final_rank, 1e-9, 1e-9, 100, 80)]


def _finite_diagnostic(value):
    if isinstance(value, dict):
        return {k: _finite_diagnostic(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_diagnostic(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def solve_response_adaptive(obj, *, state=None, nac_pair=None, tol=1e-8,
                            stages=None, first_rank=None, poor_contraction=.5,
                            progress=None, verbose=False, initial_vector=None,
                            start_stage=None, max_attempts=None, ci_inner_solver='cr'):
    """Return the best vector and certificate, which can still be unsuccessful.

    progress(record, vector) is called before/after expensive attempts so an
    external benchmark can persist both failures and the retained iterate.
    A small inner residual never authorizes release of a physical derivative.
    max_attempts bounds completed correction attempts across stages. It does
    not change the certificate tolerance or authorize an unfinished derivative.
    """
    if (state is None) == (nac_pair is None):
        raise ValueError('Specify exactly one gradient state or NAC pair')
    states = [state] if nac_pair is None else list(nac_pair)
    if any(isinstance(s, bool) or int(s) != s or not 0 <= s < obj.nstates for s in states):
        raise ValueError('Response state index is outside the reference roots')
    if not np.isfinite(tol) or tol <= 0 or not 0 < poor_contraction < 1:
        raise ValueError('Invalid outer tolerance or contraction threshold')
    if ci_inner_solver not in {'cr', 'cr_reliable'}:
        raise ValueError('Adaptive inner solver must be cr or cr_reliable')
    if max_attempts is not None:
        if isinstance(max_attempts, bool) or int(max_attempts) != max_attempts or max_attempts < 1:
            raise ValueError('max_attempts must be a positive integer or None')
        max_attempts = int(max_attempts)
    final_rank = obj._m_compress
    if final_rank is None or isinstance(final_rank, bool) or int(final_rank) != final_rank or final_rank < 1:
        raise ValueError('An explicit positive final response rank is required')
    final_rank = int(final_rank)
    stages = list(default_stages(final_rank, first_rank) if stages is None else stages)
    if not stages:
        raise ValueError('At least one correction stage is required')
    for stage in stages:
        stage.validate()
        if stage.inner_rank > final_rank:
            raise ValueError('Inner rank exceeds the final response rank')
    if any(a.inner_rank > b.inner_rank or a.ci_rtol < b.ci_rtol or a.orbital_tol < b.orbital_tol
           for a, b in zip(stages, stages[1:])):
        raise ValueError('Stages must increase rank and tighten tolerances monotonically')
    names = [s.name for s in stages]
    if start_stage is None:
        start_stage = names[0]
    if len(set(names)) != len(names) or start_stage not in names:
        raise ValueError('Correction stage names must be unique and include start_stage')
    stage_start = names.index(start_stage)

    started = time.monotonic()
    kind = 'nac' if nac_pair is not None else 'grad'
    if nac_pair is not None:
        if len(nac_pair) != 2 or nac_pair[0] == nac_pair[1]:
            raise ValueError('NAC requires two distinct states')
        state = int(nac_pair[0])
    else:
        state = int(state)
    # Build reference-dependent caches before any lower-rank inner operation.
    obj._build_eris_cache()
    obj._build_hcc_state_cache()
    rhs = obj.build_rhs_nac_mps(nac_pair) if kind == 'nac' else obj.build_rhs_mps(state)
    rhs, _ = obj.project_vector_ci_mps(rhs, label='ADAPT-PHYSICAL-RHS', mode='all')
    # A restored vector is a guess, never an inherited convergence verdict.
    # The benchmark loader checks representation/provenance; the original
    # equation is always reconstructed and certified afresh here.
    z = obj.zero_vector_mps('ADAPT-ZERO') if initial_vector is None else initial_vector
    measured = {}
    cert = certify_response(obj, z, state=state, rhs=rhs, project=False,
        rhs_kind=kind, nac_pair=nac_pair, tol=tol, solver='adaptive_defect_correction',
        residual_out=measured)
    initial = cert.to_dict()
    if not np.isfinite(cert.true_residual_relative):
        raise RuntimeError('Original response equation has a nonfinite residual')
    history = []
    record = {'stages': [asdict(s) for s in stages], 'final_response_rank': final_rank,
              'target_relative_residual': tol, 'poor_contraction': poor_contraction,
              'initial_certificate': initial, 'history': history, 'complete': False,
              'initial_vector_supplied': initial_vector is not None,
              'start_stage': start_stage, 'max_attempts': max_attempts,
              'ci_inner_solver': ci_inner_solver}

    def attempt_budget_reached():
        return max_attempts is not None and len(history) >= max_attempts

    def publish(stage=None):
        record.update(current_certificate=cert.to_dict(), active_stage=stage,
                      algorithm_wall_s=time.monotonic()-started)
        if progress is not None:
            progress(record, z)

    publish()
    for stage in stages[stage_start:]:
        if cert.converged or attempt_budget_reached():
            break
        for _ in range(stage.attempts):
            if cert.converged or attempt_budget_reached():
                break
            residual, _ = obj.project_vector_ci_mps(measured['vector'],
                label=f'ADAPT-DEFECT-{len(history)}', mode='all')
            norm = float(residual.norm())
            if not np.isfinite(norm) or norm <= 0:
                raise RuntimeError('Failed certificate has no finite nonzero projected defect')
            normalized = residual.scaled(1. / norm, label='ADAPT-NORMALIZED-DEFECT')
            previous = cert.true_residual_relative
            row = {'attempt': len(history)+1, 'stage': stage.name,
                   'input_defect_norm': norm, 'previous_relative_residual': previous,
                   'settings': asdict(stage), 'retained': False, 'complete': False}
            history.append(row)
            publish(stage.name)
            attempt_start = time.monotonic()
            try:
                kappa, ci, info, meta = solve_state_sweep_schur(obj, state,
                    rhs=normalized, orb_tol=stage.orbital_tol,
                    orb_max_iter=stage.orbital_max_iter, ci_tol=1e-11,
                    ci_m_loop=stage.inner_rank, ci_schedule_final=[final_rank]*2,
                    ci_inner_solver=ci_inner_solver, ci_normalize_rhs=True,
                    ci_cr_rtol=stage.ci_rtol, ci_cr_max_iter=stage.ci_max_iter,
                    residual_tol=tol, verbose=verbose)
                if obj._m_compress != final_rank:
                    raise RuntimeError('Inner solve did not restore the final response rank')
                delta = MPSKrylovVector(obj, kappa, ci, label='ADAPT-CORRECTION')
                candidate = z.add_scaled(delta, norm, label='ADAPT-CANDIDATE')
                next_measured = {}
                candidate_cert = certify_response(obj, candidate, state=state,
                    rhs=rhs, project=False, rhs_kind=kind, nac_pair=nac_pair,
                    tol=tol, solver='adaptive_defect_correction', residual_out=next_measured)
                value = candidate_cert.true_residual_relative
                leak = candidate_cert.root_projector_leakage
                valid = (np.isfinite(value) and value >= 0 and leak is not None
                         and np.isfinite(leak) and leak < 1e-6)
                improved = bool(valid and value < previous)
                row.update(complete=True, retained=improved, inner_info=int(info),
                           inner_solver_metadata=_finite_diagnostic(meta),
                           candidate_certificate=_finite_diagnostic(candidate_cert.to_dict()),
                           nonfinite_candidate=not bool(np.isfinite(value)),
                           contraction=float(value/previous) if np.isfinite(value) else None)
                if improved:
                    z, cert, measured = candidate, candidate_cert, next_measured
            except Exception as exc:
                row.update(complete=True, error=repr(exc))
                row['wall_s'] = time.monotonic()-attempt_start
                publish(stage.name)
                raise
            row['wall_s'] = time.monotonic()-attempt_start
            if verbose:
                print(f"[adaptive] {stage.name} attempt {row['attempt']}: "
                      f"full residual={value:.3e}, retained={improved}", flush=True)
            publish(stage.name)
            if not improved or value/previous > poor_contraction:
                break
    record.update(complete=True, accepted=bool(cert.converged),
                  stop_reason=('converged' if cert.converged else
                               'max_attempts' if attempt_budget_reached() else 'stages_exhausted'))
    publish()
    # Snapshot before adding history to avoid recursive certificate dictionaries.
    cert.wall_s = time.monotonic()-started
    cert.extra['adaptive'] = record
    return z, cert
