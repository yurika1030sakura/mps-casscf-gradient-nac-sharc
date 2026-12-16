"""Sweep-localized coupled CP-DMRG-SA-CASSCF response solver (Schur form).

The production response solves the coupled orbital/CI linear system

    [ H_OO  H_OC ] [ z_kappa ]   [ b_kappa ]
    [ H_CO  H_CC ] [ z_C     ] = [ b_C     ]

with a single global MPS-Krylov (GMRES) iteration over mixed orbital+CI
vectors, which stores and orthogonalizes a growing Arnoldi basis of full MPS
objects.  This module solves the same system by block elimination:

    (H_OO - H_OC H_CC^{-1} H_CO) z_kappa = b_kappa - H_OC H_CC^{-1} b_C
    z_C = H_CC^{-1} (b_C - H_CO z_kappa)

The small dense orbital Schur system is solved with a standard dense GMRES,
while every H_CC^{-1} application is a per-site sweep solve done by block2's
own linear solver (DMRGDriver.multiply with left_mpo = H_CC - E_i), with the
state root projected out.  The CI work is therefore handled by block2's
optimized sweeps instead of a global Krylov pile of mixed MPS vectors.

Correctness is verified independently of the block algebra: the assembled
solution is checked against the true residual of the *global* operator
(obj.matvec_mps). A returned vector can still fail this check; its status and
residual must be inspected before derivative assembly or downstream use.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse.linalg as spla


def _norm(obj, v):
    return float(np.sqrt(max(obj._mps_overlap(v, v), 0.0)))


def _proj_out_roots(obj, v, tag):
    """Remove every state-root component from an MPS (the matvec projector P)."""
    out = v
    for j, sm in enumerate(obj._state_mps):
        ov = obj._mps_overlap(sm, out)
        if abs(ov) > 1.0e-14:
            out = obj._combine_mps(
                [(1.0, out), (-ov, sm)], tag=obj._new_tag(f"{tag}-P{j}"),
            )
    return out


def _projected_cr_refine(obj, state, wp, nw, x0, *, rtol, max_iter, report=None):
    """Root-projected conjugate-residual solve of ``P (H - E_state) P x = wp``.

    For exact lowest roots and a complete projection, the complement has
    positive shifted eigenvalues. Finite-M roots, compression and inexact
    projections do not preserve an unconditional convergence guarantee.
    Residuals are re-projected to reduce root leakage. This loop exists because
    block2's ``DMRGDriver.multiply(left_mpo=...)`` declares convergence of
    ITS OWN functional (DF ~ 1e-19, per-site Error = 0) at points whose TRUE
    residual is 1e-2..5e-2 with the default local thresholds and still ~4e-5
    at thrds=1e-12 (measured); the multiply result is therefore trusted only
    as the initial guess ``x0``, never as the accept criterion.

    ``nw`` is the norm of ``wp`` (the caller already has it).  Returns
    ``(x, rel_residual, n_iter)``.
    """
    def apply_A(v, tag):
        s = obj._sigma_mps(obj._hcc_shifted_mpo(state), v,
                           tag=obj._new_tag(tag))
        return _proj_out_roots(obj, s, tag + "P")

    x = x0
    if x is None:
        r = wp
    else:
        ax = apply_A(x, f"CR{state}-AX0")
        r = obj._combine_mps([(1.0, wp), (-1.0, ax)],
                             tag=obj._new_tag(f"CR{state}-R0"))
        r = _proj_out_roots(obj, r, f"CR{state}-R0P")
    rel = _norm(obj, r) / nw
    n_iter = 0
    if rel >= rtol and int(max_iter) > 0:
        p = r
        Ap = apply_A(r, f"CR{state}-AR")
        rAr = obj._mps_overlap(r, Ap)
        for it in range(int(max_iter)):
            n_iter = it + 1
            nAp2 = max(obj._mps_overlap(Ap, Ap), 1.0e-300)
            alpha = rAr / nAp2
            x = (obj._combine_mps([(alpha, p)],
                                  tag=obj._new_tag(f"CR{state}-X{it}"))
                 if x is None else
                 obj._combine_mps([(1.0, x), (alpha, p)],
                                  tag=obj._new_tag(f"CR{state}-X{it}")))
            r = obj._combine_mps([(1.0, r), (-alpha, Ap)],
                                 tag=obj._new_tag(f"CR{state}-R{it}"))
            r = _proj_out_roots(obj, r, f"CR{state}-RP{it}")
            rel = _norm(obj, r) / nw
            if rel < rtol:
                break
            Ar = apply_A(r, f"CR{state}-AR{it}")
            rAr_new = obj._mps_overlap(r, Ar)
            beta = rAr_new / (rAr if abs(rAr) > 1.0e-300 else 1.0e-300)
            rAr = rAr_new
            p = obj._combine_mps([(1.0, r), (beta, p)],
                                 tag=obj._new_tag(f"CR{state}-P{it}"))
            Ap = obj._combine_mps([(1.0, Ar), (beta, Ap)],
                                  tag=obj._new_tag(f"CR{state}-AP{it}"))
    if x is None:
        x = obj._zero_state_mps(state)
    # MPS applications and additions are inexact. The recurrence residual is
    # not an independent residual measurement, even when it falls below tol.
    recurrence_rel = float(rel)
    ax = apply_A(x, f"CR{state}-FINAL-AX")
    fresh = obj._combine_mps([(1.0, wp), (-1.0, ax)],
                             tag=obj._new_tag(f"CR{state}-FINAL-R"))
    fresh = _proj_out_roots(obj, fresh, f"CR{state}-FINAL-RP")
    rel = _norm(obj, fresh) / nw
    if report is not None:
        report.update(recurrence_relative_residual=recurrence_rel,
                      reapplied_relative_residual=float(rel))
    return x, float(rel), int(n_iter)


def _projected_cr_refine_reliable(obj, state, wp, nw, x0, *, rtol, max_iter,
                                  report=None, refresh_interval=8, refresh_drop=.1,
                                  gap_fraction=.1, max_rejected_restarts=3):
    """Bounded CR with explicit residual replacement and restarted directions.

    Compression invalidates a long recursively updated residual. Check it
    periodically and after a substantial decrease; restart from the best
    independently measured iterate. This is an optional numerical strategy,
    not a convergence or finite-M error bound. The outer certificate is unchanged.
    """
    if not np.isfinite(nw) or nw <= 0 or not np.isfinite(rtol) or rtol <= 0:
        raise ValueError('A positive finite RHS norm and tolerance are required')
    if isinstance(refresh_interval, bool) or int(refresh_interval) != refresh_interval or refresh_interval < 1:
        raise ValueError('refresh_interval must be a positive integer')
    if not 0 < refresh_drop < 1 or not 0 < gap_fraction < 1 or int(max_iter) != max_iter or max_iter < 0:
        raise ValueError('Invalid replacement drop or iteration budget')
    if (isinstance(max_rejected_restarts, bool) or int(max_rejected_restarts) != max_rejected_restarts
            or max_rejected_restarts < 1):
        raise ValueError('max_rejected_restarts must be a positive integer')

    def copy(v, tag):
        return None if v is None else obj._copy_mps(v, tag=obj._new_tag(tag))

    def apply(v, tag):
        a = obj._sigma_mps(obj._hcc_shifted_mpo(state), v, tag=obj._new_tag(tag))
        return _proj_out_roots(obj, a, tag+'P')

    def fresh(v, tag):
        if v is None:
            return copy(wp, tag+'R'), _norm(obj, wp)/nw
        a = apply(v, tag+'A')
        r = obj._combine_mps([(1., wp), (-1., a)], tag=obj._new_tag(tag+'R'))
        r = _proj_out_roots(obj, r, tag+'RP')
        return r, _norm(obj, r)/nw

    x = None if x0 is None else _proj_out_roots(obj, x0, 'RCR-X0P')
    r, rel = fresh(x, 'RCR-INITIAL')
    if not np.isfinite(rel):
        raise ValueError('Nonfinite initial reapplied CI residual')
    best_x, best_r, best_rel = copy(x, 'RCR-BEST-X0'), copy(r, 'RCR-BEST-R0'), rel
    last_fresh = rel
    history = []
    n_iter = replacements = false_convergence = 0
    rejected_restarts = 0
    recurrence_rel = rel
    reason = 'iteration_budget'
    p = Ap = None
    for it in range(int(max_iter)):
        if rel < rtol:
            reason = 'converged'
            break
        if p is None:
            p = r
            Ap = apply(r, f'RCR-{state}-AR-RESET{it}')
            rAr = obj._mps_overlap(r, Ap)
        nAp2 = obj._mps_overlap(Ap, Ap)
        if not np.isfinite(nAp2) or not np.isfinite(rAr) or nAp2 <= 0 or abs(rAr) < 1e-300:
            reason = 'breakdown'
            break
        alpha = rAr/nAp2
        terms = [(alpha, p)] if x is None else [(1., x), (alpha, p)]
        x = obj._combine_mps(terms, tag=obj._new_tag(f'RCR-{state}-X{it}'))
        r = obj._combine_mps([(1., r), (-alpha, Ap)], tag=obj._new_tag(f'RCR-{state}-R{it}'))
        r = _proj_out_roots(obj, r, f'RCR-{state}-RP{it}')
        recurrence_rel = _norm(obj, r)/nw
        n_iter = it+1
        replace = (n_iter % int(refresh_interval) == 0 or not np.isfinite(recurrence_rel)
                   or recurrence_rel <= max(rtol, refresh_drop*last_fresh))
        if replace:
            rr, measured = fresh(x, f'RCR-CHECK{it}')
            # A check need not destroy conjugacy. Compare vectors, not only
            # their norms (opposite residuals can have equal norms). The gap
            # threshold is relative to the measured residual, not the RHS.
            gap_squared = (obj._mps_overlap(rr, rr) + obj._mps_overlap(r, r)
                           - 2*obj._mps_overlap(rr, r))
            gap = float(np.sqrt(max(gap_squared, 0.)))/nw
            restart = (not np.isfinite(gap) or not np.isfinite(measured)
                       or gap > gap_fraction*measured
                       or measured > best_rel*(1+1e-12)
                       or (recurrence_rel < rtol and measured >= rtol))
            improved = bool(np.isfinite(measured) and measured < best_rel)
            false_convergence += int(recurrence_rel < rtol and measured >= rtol)
            history.append({'iteration':n_iter,
                            'recurrence_relative':float(recurrence_rel) if np.isfinite(recurrence_rel) else None,
                            'reapplied_relative':float(measured) if np.isfinite(measured) else None,
                            'retained':improved,'restarted':bool(restart),
                            'gap_relative_to_rhs':gap if np.isfinite(gap) else None})
            if improved:
                best_x, best_r, best_rel = copy(x, 'RCR-BEST-X'), copy(rr, 'RCR-BEST-R'), measured
                rejected_restarts = 0
            if measured < rtol:
                reason = 'converged'
                break
            if restart:
                # Restart conjugacy: a replaced residual is not the old recurrence.
                x, r = copy(best_x, 'RCR-RESTART-X'), copy(best_r, 'RCR-RESTART-R')
                rel = last_fresh = best_rel
                p = Ap = None
                replacements += 1
                if not improved:
                    rejected_restarts += 1
                    if rejected_restarts >= max_rejected_restarts:
                        # Repeating the same best iterate and direction under
                        # unchanged fitting settings is not additional progress.
                        reason = 'rejected_restart_limit'
                        break
                continue
            rel = last_fresh = measured
        Ar = apply(r, f'RCR-{state}-AR{it}')
        rAr_new = obj._mps_overlap(r, Ar)
        beta = rAr_new/rAr
        if not np.isfinite(beta):
            reason = 'breakdown'
            break
        rAr = rAr_new
        p = obj._combine_mps([(1., r), (beta, p)], tag=obj._new_tag(f'RCR-{state}-P{it}'))
        Ap = obj._combine_mps([(1., Ar), (beta, Ap)], tag=obj._new_tag(f'RCR-{state}-AP{it}'))
    # Include the last partial interval, and measure the vector actually returned.
    _, measured = fresh(x, 'RCR-LAST')
    if np.isfinite(measured) and measured < best_rel:
        best_x = copy(x, 'RCR-FINAL-BEST')
    # Compressed solution updates can reintroduce reference-root components
    # even when every residual was projected. Reapply the equation to the
    # projected vector that will actually be returned.
    if best_x is not None:
        best_x = _proj_out_roots(obj, best_x, 'RCR-FINAL-XP')
    _, final_rel = fresh(best_x, 'RCR-RETURN')
    if final_rel < rtol:
        reason = 'converged'
    elif reason == 'converged':
        reason = 'final_reapplication_not_converged'
    if report is not None:
        report.update(recurrence_relative_residual=float(recurrence_rel) if np.isfinite(recurrence_rel) else None,
                      reapplied_relative_residual=float(final_rel), residual_replacements=replacements,
                      false_convergence_events=false_convergence, replacement_history=history,
                      residual_recomputations=len(history), stop_reason=reason,
                      refresh_interval=int(refresh_interval), refresh_drop=float(refresh_drop),
                      gap_fraction=float(gap_fraction), rejected_restarts=int(rejected_restarts),
                      max_rejected_restarts=int(max_rejected_restarts))
    return obj._zero_state_mps(state) if best_x is None else best_x, float(final_rel), n_iter


def require_inverse_multiply_layout(bra, ket, projections):
    """Reject mixed one-/two-site operands before native inverse multiply.

    Read-only: native tensors, amplitudes, centers, roots and solver settings
    are preserved. The caller already owns private copies of these operands.
    """
    operands = [("bra", bra), ("ket", ket)] + [
        (f"projection[{i}]", state) for i, state in enumerate(projections)
    ]
    dots = [int(state.dot) for _, state in operands]
    if any(dot not in (1, 2) for dot in dots) or len(set(dots)) != 1:
        detail = "; ".join(
            f"{role}: tag={state.info.tag}, dot={int(state.dot)}, "
            f"center={int(state.center)}, canonical={state.canonical_form}"
            for role, state in operands
        )
        raise RuntimeError(
            "CI inverse multiply requires matching native dot layouts; " + detail
        )


def _ci_block_inverse(obj, w_list, *, n_sweeps, tol, solver_type, proj_weight,
                      bra_schedule=None, noises=None, hcc_weight_scaling=True,
                      inner_solver="multiply_cr", thrds=None,
                      cr_rtol=1.0e-9, cr_max_iter=200,
                      proj_all_roots=True, stats=None, normalize_rhs=False):
    """Apply H_CC^{-1} per state, where H_CC[i] = 2*w_i*P(H-E_i)P: solve the
    root-projected shifted system and scale by 1/(2*w_i).  Zero (or
    near-zero) slots map to the cached zero MPS.

    The true correction vector (H_CC-E)^{-1} w is intrinsically higher-rank than
    the wavefunction, so a single fixed ``bra_bond_dims=[m_compress]`` floors the
    residual (representability ceiling, not an iteration-count failure).  Passing
    a GROWING ``bra_schedule`` (+ optional ReducedPerturbative ``noises``) lets
    block2 grow |x> to its own rank -- the standard dynamical-DMRG correction
    vector.  ``bra_schedule``/``noises`` args override the obj-level
    ``_ci_bra_schedule``/``_ci_noises``; defaults reproduce the old fixed-m
    behaviour. A lower inner compression rank can reduce orbital-Schur cost,
    but neglecting the higher-rank CI tail may change the solution. The final
    response and its full residual must be evaluated at the requested outer
    rank; success at a lower rank is not assumed.

    WEIGHT SCALING (the SA!=2 stagnation fix): the CI-CI block of the coupled
    operator is H_CC[i] = 2*w_i*(H - E_i) (+ SA-gauge rank-2 corrections that
    vanish on the root-orthogonal complement), but the shifted-MPO solve
    inverts the bare (H - E_i).  ``hcc_weight_scaling=True`` divides the
    returned solution by 2*w_i so this routine applies the inverse of the SAME
    H_CC that ``matvec_mps``/the dense reference use.  For SA-2 equal weights
    2*w = 1 and the scaling is a no-op, which is why every SA-2 validation was
    blind to the missing factor while SA-3/SA-5 production runs stagnated at
    O(|1-2w|).

    INNER SOLVER (the silently-under-converged multiply fix):

    * ``"multiply"``    -- historic behavior: block2 multiply(left_mpo) alone.
      Its convergence report is not a true-residual statement: measured true
      residuals were 1e-2..5e-2 at the default local thresholds while it
      reported per-site Error = 0.
    * ``"cr"``          -- root-projected conjugate residual on the MPS
      primitives (:func:`_projected_cr_refine`). The reapplied slot residual
      is recorded even when its target is missed; the full coupled response
      is subsequently checked before acceptance.
    * ``"cr_reliable"`` -- optional bounded CR with periodic freshly applied
      residuals and restarted directions. Retains the best measured inner
      iterate; it does not relax or replace the full-response certificate.
    * ``"multiply_cr"`` -- default: multiply (with tight ``thrds``) supplies a
      rank-adapted initial guess, so ``bra_schedule``/``noises`` keep their
      meaning. The full coupled residual remains the acceptance criterion.

    ``thrds`` overrides block2's local linear-solver thresholds (block2's own
    default is [1e-6]*4+[1e-7]); when None and the inner solver is not plain
    "multiply", a tight [1e-12]*n_sweeps is used.  ``proj_all_roots`` puts ALL
    reference roots into the multiply penalty (not just the own root), so
    near-degenerate (E_j - E_i) directions are not left unprotected inside
    block2's sweeps; the CR loop projects every iterate against all roots
    exactly.  ``stats`` (optional dict) accumulates inner-solve effort and
    quality counters for the caller's certificate metadata.
    """
    if bra_schedule is not None:
        schedule = list(bra_schedule)
    else:
        schedule = list(getattr(obj, "_ci_bra_schedule", None) or [int(obj._m_compress)])
    if noises is None:
        noises = getattr(obj, "_ci_noises", None)
    inner_solver = str(inner_solver).strip().lower()
    if inner_solver not in ("multiply", "cr", "multiply_cr", "cr_reliable"):
        raise ValueError(f"unknown inner_solver {inner_solver!r}")
    if thrds is None and inner_solver != "multiply":
        thrds = [1.0e-12] * max(int(n_sweeps), 1)
    out = []
    for i, w in enumerate(w_list):
        wp = _proj_out_roots(obj, w, f"CIINV-RHS{i}")
        nw = _norm(obj, wp)
        if nw < 1.0e-13:
            out.append(obj._zero_state_mps(i))
            continue
        original_norm = nw
        if stats is not None:
            stats["n_slot_solves"] = stats.get("n_slot_solves", 0) + 1
            stats["rhs_norm_min"] = min(stats.get("rhs_norm_min", nw), nw)
            stats["rhs_norm_max"] = max(stats.get("rhs_norm_max", nw), nw)
        if normalize_rhs:
            wp = obj._scale_mps(wp, 1.0 / nw, tag=obj._new_tag(f"CIINV-UNIT{i}"))
            nw = 1.0
            if stats is not None:
                stats["normalized_slot_solves"] = stats.get("normalized_slot_solves", 0) + 1
        sol = None
        if inner_solver in ("multiply", "multiply_cr"):
            proj_list = (list(obj._state_mps) if proj_all_roots
                         else [obj._state_mps[i]])
            # Native projection setup moves MPS canonical centers in place.
            # Keep the response reference immutable, including for one-site
            # inputs whose fused representation needs preparation for reuse.
            proj_list = [obj._copy_mps(root, tag=obj._new_tag(f"CIINV-REF{i}-{j}"))
                         for j, root in enumerate(proj_list)]
            with obj._use_su2_frame():
                proj_list = [obj._driver_su2.adjust_mps(root, dot=root.dot)[0]
                             for root in proj_list]
            bra = obj._copy_mps(wp, tag=obj._new_tag(f"CIINV-BRA{i}"))
            kw = dict(
                left_mpo=obj._hcc_shifted_mpo(i),
                n_sweeps=int(n_sweeps), tol=float(tol),
                bra_bond_dims=schedule,
                proj_mpss=proj_list,
                proj_weights=[float(proj_weight)] * len(proj_list),
                linear_max_iter=4000, solver_type=solver_type, iprint=0,
            )
            if thrds is not None:
                kw["thrds"] = [float(t) for t in thrds]
            if noises is not None:
                kw["noises"] = list(noises)
            with obj._use_su2_frame():
                require_inverse_multiply_layout(bra, wp, proj_list)
                obj._driver_su2.multiply(bra, obj._identity(), wp, **kw)
            sol = _proj_out_roots(obj, bra, f"CIINV-SOL{i}")
            if stats is not None:
                stats["n_multiply"] = stats.get("n_multiply", 0) + 1
        if inner_solver in ("cr", "multiply_cr", "cr_reliable"):
            cr_report = {}
            refine = _projected_cr_refine_reliable if inner_solver == 'cr_reliable' else _projected_cr_refine
            sol, rel, n_it = refine(
                obj, i, wp, nw, sol, rtol=float(cr_rtol),
                max_iter=int(cr_max_iter), report=cr_report)
            if stats is not None:
                stats["cr_iters_total"] = stats.get("cr_iters_total", 0) + n_it
                stats["cr_iters_max"] = max(stats.get("cr_iters_max", 0), n_it)
                stats["cr_rel_resid_worst"] = max(
                    stats.get("cr_rel_resid_worst", 0.0), float(rel))
                stats["cr_recurrence_resid_worst"] = max(
                    stats.get("cr_recurrence_resid_worst", 0.0),
                    cr_report["recurrence_relative_residual"] or 0.)
                for key in ['residual_replacements', 'false_convergence_events']:
                    stats['cr_'+key] = stats.get('cr_'+key, 0) + cr_report.get(key, 0)
        scale = original_norm if normalize_rhs else 1.0
        if hcc_weight_scaling:
            w_i = float(np.asarray(obj.weights).ravel()[i])
            if w_i > 0.0:
                scale /= 2.0 * w_i
        if scale != 1.0:
            sol = obj._scale_mps(sol, scale, tag=obj._new_tag(f"CIINV-WSC{i}"))
        out.append(sol)
    return out


def _ci_block_inverse_at_rank(obj, w_list, *, compression_rank=None, **options):
    """Limit all inner MPS algebra, including CR, and restore the outer cap.

    A block2 bra schedule alone does not control CR sigma applications or
    additions. The reference-state caches must already have been built at
    the outer rank, as solve_state_sweep_schur does before entering here.
    """
    original = obj._m_compress
    if compression_rank is not None:
        rank = int(compression_rank)
        if rank < 1 or rank != compression_rank:
            raise ValueError('Inner compression rank must be a positive integer')
        obj._m_compress = rank if original is None else min(rank, int(original))
    try:
        return _ci_block_inverse(obj, w_list, **options)
    finally:
        obj._m_compress = original


def solve_state_sweep_schur(
    obj,
    state: int,
    *,
    rhs=None,
    orb_tol: float = 1.0e-9,
    orb_max_iter: int = 200,
    ci_sweeps: int = 50,
    ci_tol: float = 1.0e-11,
    solver_type: str = "MinRes",
    proj_weight: float = 1.0e3,
    residual_tol: float | None = None,
    ci_m_loop: int | None = None,
    ci_schedule_final: list | None = None,
    ci_noises_final: list | None = None,
    verbose: bool = False,
    kappa_only: bool = False,
    hcc_weight_scaling: bool = True,
    ci_inner_solver: str = "multiply_cr",
    ci_thrds: list | None = None,
    ci_cr_rtol: float | None = None,
    ci_cr_max_iter: int = 200,
    ci_proj_all_roots: bool = True,
    ci_normalize_rhs: bool = False,
    checkpoint_path=None,
    checkpoint_resume: bool = True,
    deadline_ts: float | None = None,
    checkpoint_options: dict | None = None,
    perturbation_id: str | None = None,
    orb_preconditioning: str = "left",
):
    """Solve the CP response for ``state`` by the sweep-localized Schur method.

    Returns ``(kappa, ci_mps_list, info, meta)`` matching ``obj.solve_mps``.

    Inner CI-solve controls (see :func:`_ci_block_inverse` for semantics):
    ``ci_inner_solver`` in {"multiply_cr" (default), "cr", "cr_reliable", "multiply"};
    ``ci_thrds`` block2 local linear-solver thresholds (None -> tight
    [1e-12]*ci_sweeps unless plain "multiply", which keeps block2 defaults);
    ``ci_cr_rtol`` per-slot true-residual target of the CR refinement
    (None -> max(1e2*ci_tol, 1e-11)); ``ci_proj_all_roots`` penalizes all
    reference roots (not just the own root) inside block2 multiply sweeps.
    All resolved settings and inner-solve effort counters are recorded in
    the returned ``meta`` so certificates can carry them.

    Checkpoint/restart (``checkpoint_path`` not None; see
    :mod:`response_checkpoint`): the solve persists atomically after EVERY
    orbital-GMRES iteration -- the current orbital iterate, the iteration
    index, the residual history, the log of completed Schur applies, and a
    full identity block.  A later run resumes only on a bit-for-bit
    identity match (active space, rotation, geometry, basis, M, weights,
    solver settings, runtime code blob hashes) and replays the logged
    applies -- the expensive part -- so the resumed run walks the SAME
    single Arnoldi cycle instead of restarting it.  ``deadline_ts`` (unix
    seconds) makes the solve stop cleanly at a fresh checkpoint and raise
    :class:`response_checkpoint.ResponseDeadlineReached` rather than being
    killed mid-write.  With ``checkpoint_path=None`` nothing changes.
    """
    state = int(state)
    if orb_preconditioning not in {"left", "right"}:
        raise ValueError("orb_preconditioning must be 'left' or 'right'")
    obj._build_eris_cache()
    obj._build_hcc_state_cache()
    if rhs is None:
        rhs = obj.build_rhs_mps(state)

    b_kappa = obj._canonical_kappa(rhs.kappa)
    b_ci = rhs.ci_mps
    pack = obj.mc.pack_uniq_var
    unpack = obj.mc.unpack_uniq_var
    n_orb = pack(b_kappa).size

    import time as _time
    _loop_sched = [int(ci_m_loop)] if ci_m_loop is not None else None

    # Resolve the inner-solve settings ONCE so the meta/certificate records
    # exactly what was used.
    ci_inner_solver = str(ci_inner_solver).strip().lower()
    if ci_thrds is None and ci_inner_solver != "multiply":
        ci_thrds_used = [1.0e-12] * max(int(ci_sweeps), 1)
    elif ci_thrds is not None:
        ci_thrds_used = [float(t) for t in ci_thrds]
    else:
        ci_thrds_used = None
    ci_cr_rtol_used = (float(ci_cr_rtol) if ci_cr_rtol is not None
                       else max(1.0e2 * float(ci_tol), 1.0e-11))
    inner_stats: dict = {}

    # ------------------------------------------------------------ checkpoint
    # Built BEFORE any expensive block is entered so a resume can skip them.
    ckpt = None
    loaded = None
    _RDR = None
    TAIL_FACTOR = 3.0
    if checkpoint_path is not None:
        import response_checkpoint as _rc
        _RDR = _rc
        solver_settings = {
            "orb_tol": float(orb_tol),
            "orb_max_iter": int(orb_max_iter),
            "orb_preconditioning": orb_preconditioning,
            "ci_sweeps": int(ci_sweeps),
            "ci_tol": float(ci_tol),
            "solver_type": str(solver_type),
            "proj_weight": float(proj_weight),
            "residual_tol": (float(residual_tol)
                             if residual_tol is not None else None),
            "ci_m_loop": (int(ci_m_loop) if ci_m_loop is not None else None),
            "ci_schedule_final": (list(ci_schedule_final)
                                  if ci_schedule_final is not None else None),
            "ci_noises_final": (list(ci_noises_final)
                                if ci_noises_final is not None else None),
            "kappa_only": bool(kappa_only),
            "hcc_weight_scaling": bool(hcc_weight_scaling),
            "ci_inner_solver": ci_inner_solver,
            "ci_thrds": (list(ci_thrds_used) if ci_thrds_used is not None
                         else None),
            "ci_cr_rtol": float(ci_cr_rtol_used),
            "ci_cr_max_iter": int(ci_cr_max_iter),
            "ci_proj_all_roots": bool(ci_proj_all_roots),
            "ci_normalize_rhs": bool(ci_normalize_rhs),
        }
        b_kappa_norm = float(np.linalg.norm(pack(b_kappa)))
        b_ci_sq = sum(max(obj._mps_overlap(c, c), 0.0) for c in b_ci)
        # The active-space state energies the solve actually shifts H_CC by.
        # On the MPS path (mps_only) these are ``_eci0_mps_cache``, built by
        # ``_build_hcc_state_cache()`` above; the FCI-backed path exposes
        # ``E_states_active``.  Take whichever this object really used -- a
        # checkpoint must be gated on the numbers that entered the operator,
        # not on a parallel quantity that happens to be nearby.
        _E = getattr(obj, "_eci0_mps_cache", None)
        if _E is None:
            _E = getattr(obj, "E_states_active", None)
        if _E is None:
            raise RuntimeError(
                "checkpointing needs the per-state active energies; neither "
                "_eci0_mps_cache nor E_states_active is populated on "
                f"{type(obj).__name__}")
        physics = {
            "E_states_active": [float(e) for e in _E],
            "b_kappa_norm": b_kappa_norm,
            "b_norm": float(np.sqrt(b_kappa_norm ** 2 + b_ci_sq)),
        }
        _ck_opts = dict(checkpoint_options or {})
        # not a store setting: how much of a loop apply to reserve for the
        # high-m tail stages before one has been measured
        TAIL_FACTOR = float(_ck_opts.pop("tail_cost_factor", TAIL_FACTOR))
        # The RIGHT-HAND SIDE goes INSIDE the identity, both blocks, direction
        # included -- not beside it as two scalar norms.  ``rhs=`` used to be
        # absent from solver_settings and hence from the identity block; a
        # negated RHS left b_kappa_norm and b_norm bit-identical, so the resume
        # was accepted, adopted the stored rhs_schur, replayed every Schur
        # apply and returned a kappa with 200% relative error whose inherited
        # residual history claimed 3.2e-17.
        # ``build_identity`` fingerprints ``rhs`` ITSELF and hands the vectors
        # back through ``rhs_vectors_out``: one fingerprint call, and the
        # identity is derived from the object this solve is about to use rather
        # than from a fingerprint the caller supplies.  A precomputed
        # ``rhs_ident=`` was never re-derived, so a stale one resumed against
        # another perturbation's Krylov space (adversary round 2, W2).
        _rhs_vecs: dict = {}
        _identity = _rc.build_identity(obj, state,
                                       solver_settings=solver_settings,
                                       rhs=rhs, rhs_vectors_out=_rhs_vecs,
                                       perturbation_id=perturbation_id)
        ckpt = _rc.ResponseCheckpoint(
            checkpoint_path, _identity,
            physics, deadline_ts=deadline_ts, rhs_vectors=_rhs_vecs,
            **_ck_opts,
        )
        loaded = ckpt.load(resume=bool(checkpoint_resume))
        if verbose:
            print(f"  [ckpt] {ckpt.resume_report}", flush=True)
        if ckpt.path_collision:
            # A checkpoint EXISTS at this path, its identity differs ONLY in
            # the right-hand side, and neither side declared which
            # perturbation it is.  Recomputing would be correct but would also
            # overwrite the other solve's banked Schur applies -- and would do
            # so again on every requeue, silently, which is the exact loss
            # checkpointing exists to prevent (~650 core-h on job 40187146).
            # ``mps_gonogo_certified.py:211`` names the file
            # ``{SYS}_{RUNG}{TAG}_S{st}.npz``, keyed by STATE ALONE, while each
            # pilot task needs several solves per state (the state gradient
            # plus the same-spin NAC pairs).  Fail here, at zero compute cost,
            # and name the fix.
            raise ValueError(
                "solve_state_sweep_schur: checkpoint path collision. "
                f"{checkpoint_path!r} already holds a checkpoint for a "
                "DIFFERENT right-hand side at this same state, and no "
                "perturbation_id was declared on either side, so the path "
                "cannot tell the two solves apart. Resuming it would solve "
                "the other problem; recomputing over it would destroy its "
                "banked Schur applies. Give each perturbation its own "
                "checkpoint_path, or pass perturbation_id= to name it. "
                f"Detail: {ckpt.path_collision}")

    # The final z_C solve runs at the HIGH adaptive schedule (production:
    # [800,800] vs ci_m_loop=256) and the true-residual arbiter is a full
    # global matvec, so neither can be priced from a loop apply.  Reserve a
    # MEASURED cost when a previous run banked one, otherwise TAIL_FACTOR x the
    # loop apply -- and bank this run's measurement for the next requeue.
    _tail_cost = {"final_ci": None, "true_residual": None}
    if loaded is not None:
        for _k in list(_tail_cost):
            _v = loaded.array(f"wall_{_k}")
            if _v is not None and np.asarray(_v).size:
                _tail_cost[_k] = float(np.asarray(_v).ravel()[0])

    def _tail_reserve(stage):
        known = _tail_cost.get(stage)
        if known is not None:
            return known
        return None if ckpt is None else TAIL_FACTOR * ckpt.expected_apply_cost_s()

    def _bank_tail_cost(stage, wall_s):
        _tail_cost[stage] = float(wall_s)
        if ckpt is not None:
            ckpt.set_extra_array(f"wall_{stage}", [float(wall_s)])
            ckpt.record_tail_work(stage, wall_s)

    def _ckpt_guard(stage, *, kappa=None, next_cost_s=None):
        """Stop cleanly at a fresh checkpoint if the wall is too close."""
        if ckpt is None:
            return
        if next_cost_s is None and stage in _tail_cost:
            next_cost_s = _tail_reserve(stage)
        if not ckpt.should_stop(next_cost_s=next_cost_s):
            return
        if ckpt.would_starve():
            # Stopping again would replay the log, hit this same guard, and
            # stop again.  Fail LOUDLY with a different exception so a requeue
            # wrapper does not burn the farm's compute on a cycle that cannot
            # terminate.
            msg = ckpt.starvation_message(stage, next_cost_s=next_cost_s)
            ckpt.save(stage=f"starved:{stage}", kappa=kappa)
            raise _RDR.ResponseRequeueStarvation(msg)
        msg = ckpt.stop_message(next_cost_s=next_cost_s)
        ckpt.stopped_by_deadline = True
        ckpt.save(stage=f"deadline:{stage}", kappa=kappa)
        raise _RDR.ResponseDeadlineReached(
            msg, checkpoint_path=str(ckpt.path), stage=stage,
            iteration=ckpt._iteration, applies=len(ckpt._mv_in))

    def Hcc_inv(w_list):
        # A cheaper inner approximation; its adequacy is decided by the final
        # full response residual, never by the orbital recurrence alone.
        return _ci_block_inverse_at_rank(
            obj, w_list, compression_rank=ci_m_loop,
            n_sweeps=ci_sweeps, tol=ci_tol,
            solver_type=solver_type, proj_weight=proj_weight,
            bra_schedule=_loop_sched, hcc_weight_scaling=hcc_weight_scaling,
            inner_solver=ci_inner_solver, thrds=ci_thrds_used,
            cr_rtol=ci_cr_rtol_used, cr_max_iter=ci_cr_max_iter,
            proj_all_roots=ci_proj_all_roots, stats=inner_stats,
            normalize_rhs=ci_normalize_rhs,
        )

    def Hcc_inv_final(w_list):
        # The actual response vector z_C: solve once at the high ADAPTIVE schedule
        # (grow to the correction vector's own rank).
        return _ci_block_inverse(
            obj, w_list, n_sweeps=max(int(ci_sweeps),
                                      len(ci_schedule_final) if ci_schedule_final else 1),
            tol=ci_tol, solver_type=solver_type, proj_weight=proj_weight,
            bra_schedule=ci_schedule_final, noises=ci_noises_final,
            hcc_weight_scaling=hcc_weight_scaling,
            inner_solver=ci_inner_solver, thrds=ci_thrds_used,
            cr_rtol=ci_cr_rtol_used, cr_max_iter=ci_cr_max_iter,
            proj_all_roots=ci_proj_all_roots, stats=inner_stats,
            normalize_rhs=ci_normalize_rhs,
        )

    # --- build dense H_OO once by probing (small relative to the determinant
    #     space; absolute size depends on the orbital partition) ---
    M_OO = None
    if loaded is not None:
        cand = loaded.array("M_OO")
        if cand is not None and cand.shape == (n_orb, n_orb):
            M_OO = np.array(cand, dtype=float)
    if M_OO is None:
        M_OO = np.zeros((n_orb, n_orb))
        for k in range(n_orb):
            e = np.zeros(n_orb); e[k] = 1.0
            kap = obj._canonical_kappa(unpack(e))
            M_OO[:, k] = pack(obj._canonical_kappa(obj.H_OO_apply(kap)))
    if ckpt is not None:
        # write-once sidecar: M_OO is n_orb x n_orb (~3.0 GB at production
        # n_orb=19347), so it must never ride the per-iteration write
        ckpt.set_sidecar_array("M_OO", M_OO)

    # symmetric eigendecomposition for a regularized (pseudo-inverse)
    # orbital preconditioner -- robust to a near-singular orbital Hessian
    A_sym = 0.5 * (M_OO + M_OO.T)
    hoo_w, hoo_V = np.linalg.eigh(A_sym)
    hoo_scale = max(1.0, float(np.max(np.abs(hoo_w))))
    hoo_keep = np.abs(hoo_w) > 1.0e-8 * hoo_scale

    def hoo_precond(y):
        c = hoo_V.T @ np.asarray(y)
        c = np.where(hoo_keep, c / np.where(hoo_keep, hoo_w, 1.0), 0.0)
        return hoo_V @ c

    kept = hoo_w[hoo_keep]
    hoo_diag = {
        "HOO_eig_min_abs": float(np.min(np.abs(hoo_w))),
        "HOO_eig_max_abs": float(np.max(np.abs(hoo_w))),
        "HOO_rank_eff": int(np.count_nonzero(hoo_keep)),
        "HOO_cond_eff": (float(np.max(np.abs(kept)) / np.min(np.abs(kept)))
                         if kept.size else None),
    }

    # --- Schur RHS:  b_kappa - H_OC H_CC^{-1} b_C ---
    rhs_schur = None
    if loaded is not None:
        cand = loaded.array("rhs_schur")
        if cand is not None and cand.size == n_orb:
            # Reusing the checkpointed Schur RHS saves one H_CC^-1 block solve
            # AND makes the replayed GMRES bit-identical to the original run.
            # It is safe because the identity block already matched and the
            # final answer is still arbitrated by the freshly built true
            # residual below.
            rhs_schur = np.array(cand, dtype=float).ravel()
    if rhs_schur is None:
        _ckpt_guard("schur_rhs")
        _t_rhs = _time.perf_counter()
        binv = Hcc_inv(b_ci)
        rhs_schur = pack(b_kappa) - pack(
            obj._canonical_kappa(obj.H_OC_apply_mps(binv))
        )
        if ckpt is not None:
            # the RHS solve costs one H_CC^-1 apply: price the deadline guard
            # from it until a real Schur apply has been timed
            ckpt.apply_cost_hint_s = max(
                float(ckpt.apply_cost_hint_s or 0.0),
                float(_time.perf_counter() - _t_rhs))
    if ckpt is not None:
        ckpt.set_extra_array("rhs_schur", rhs_schur)
        ckpt.save(stage="prep")

    n_schur_applies = {"count": 0}

    _krylov = {"x": [], "y": []}

    def schur_matvec(x):
        xv = np.asarray(x, dtype=float).ravel()
        if ckpt is not None:
            served = ckpt.replay_lookup(xv)
            if served is not None:
                # replayed from the checkpoint: no H_CC^-1 solve paid
                _krylov["x"].append(np.array(xv))
                _krylov["y"].append(np.array(served))
                return np.array(served)
            _ckpt_guard("schur_apply")
        n_schur_applies["count"] += 1
        _t_ap = _time.perf_counter()
        kap = obj._canonical_kappa(unpack(xv))
        hco = obj.H_CO_apply_mps(kap)                 # orbital -> CI
        z = Hcc_inv(hco)                              # H_CC^{-1} H_CO x
        hoc = obj._canonical_kappa(obj.H_OC_apply_mps(z))   # CI -> orbital
        hoo = obj._canonical_kappa(obj.H_OO_apply(kap))
        out = pack(hoo - hoc)
        _krylov["x"].append(np.array(xv))
        _krylov["y"].append(np.array(out))
        if ckpt is not None:
            ckpt.record_apply(xv, out, _time.perf_counter() - _t_ap)
            # The apply is THE expensive event; persist it immediately so a
            # kill between two applies never re-pays for one already done.
            ckpt.save(stage="schur_apply")
        return out

    def _gmres_iterate_packed():
        """The GMRES iterate reconstructed from the logged Krylov pairs.

        scipy calls ``matvec`` on the orthonormal Arnoldi vectors, so
        ``span{x_j}`` IS the Krylov space of this cycle and the left-
        preconditioned least-squares problem
        ``min_c || M(rhs_schur - sum_j c_j y_j) ||`` has the same minimizer
        GMRES itself computes.  This gives a real orbital response vector to
        persist at every iteration (GMRES's own ``pr_norm`` callback exposes
        only a residual norm), and doubles as a self-check: at the last
        iteration it must agree with what ``spla.gmres`` returns.
        """
        if not _krylov["x"]:
            return np.zeros(n_orb)
        X = np.asarray(_krylov["x"]).T                 # (n_orb, k)
        Y = np.asarray(_krylov["y"]).T
        if orb_preconditioning == "left":
            MY = np.asarray([hoo_precond(Y[:, j]) for j in range(Y.shape[1])]).T
            Mr = hoo_precond(rhs_schur)
        else:
            # Logged x-vectors already include the right preconditioner.
            # Minimize the physical Schur residual in their span.
            MY, Mr = Y, rhs_schur
        c, *_ = np.linalg.lstsq(MY, Mr, rcond=None)
        return X @ c

    S = spla.LinearOperator((n_orb, n_orb), matvec=schur_matvec, dtype=np.float64)
    _gm = {"it": 0, "t0": _time.perf_counter()}

    def _gmres_cb(rk):
        _gm["it"] += 1
        rv = float(rk) if np.isscalar(rk) else float(np.linalg.norm(rk))
        if verbose:
            print(f"  [schur] orbital-GMRES iter {_gm['it']} resid={rv:.3e} "
                  f"n_schur_applies={n_schur_applies['count']} "
                  f"wall={_time.perf_counter() - _gm['t0']:.0f}s", flush=True)
        if ckpt is not None:
            # record_residual fails closed: a replayed iteration whose residual
            # disagrees with the checkpointed one ends the replay (or raises).
            ckpt.record_residual(_gm["it"], rv)
            ckpt.save(stage="orb_iter", kappa=_gmres_iterate_packed(),
                      iteration=_gm["it"])

    # ONE Arnoldi cycle, no restarts: the moderate-m loop CI-solve floors the TRUE
    # residual (the metric scipy's rtol checks) at the m-noise level, and scipy's
    # restart cycles re-trigger residual spikes around that floor (observed
    # oscillation iter12=3e-10 -> iter13=4.5e-6).  GMRES is monotone WITHIN a
    # single Arnoldi cycle, so restart=orb_max_iter+maxiter=1 converges
    # monotonically to the noise floor and returns the best iterate -- no
    # oscillation, and size-robust (no per-size tol tuning needed).
    if orb_preconditioning == "right":
        gmres_operator = spla.LinearOperator((n_orb,n_orb),
                            matvec=lambda y: schur_matvec(hoo_precond(y)),dtype=np.float64)
        gmres_preconditioner = None
    else:
        gmres_operator = S
        gmres_preconditioner = spla.LinearOperator((n_orb,n_orb),matvec=hoo_precond,dtype=np.float64)
    solved, orb_info = spla.gmres(
        gmres_operator, rhs_schur, rtol=orb_tol, atol=0.0,
        restart=int(orb_max_iter), maxiter=1,
        M=gmres_preconditioner,
        callback=_gmres_cb, callback_type="pr_norm",
    )
    z_packed = hoo_precond(solved) if orb_preconditioning == "right" else solved
    z_kappa = obj._canonical_kappa(unpack(z_packed))
    ckpt_diag = {}
    if ckpt is not None:
        recon = _gmres_iterate_packed()
        denom = max(float(np.linalg.norm(z_packed)), 1.0e-300)
        ckpt_diag["kappa_reconstruction_rel_dev"] = float(
            np.linalg.norm(recon - z_packed) / denom)
        ckpt.set_extra_array("kappa_gmres", np.asarray(z_packed, float).ravel())
        ckpt.save(stage="orb_done", kappa=z_packed, iteration=_gm["it"])
    if verbose:
        print(f"  [schur] orbital-GMRES done: info={orb_info} iters={_gm['it']} "
              f"total_schur_applies={n_schur_applies['count']} "
              f"wall={_time.perf_counter() - _gm['t0']:.0f}s", flush=True)

    if kappa_only:
        # Cheap orbital-only solve for the per-size m-convergence audit: the
        # moderate-m loop's adequacy is size-dependent (at larger CAS the same m
        # covers less of the higher-rank CI space), so the caller compares z_kappa
        # across ci_m_loop values to verify moderate-m suffices AT THIS size
        # rather than assuming a tuning calibrated on a smaller system.
        return z_kappa, None, int(orb_info), {
            "kappa_only": True, "orb_iters": int(_gm["it"]),
            "checkpoint": (ckpt.report() if ckpt is not None else None),
            **ckpt_diag,
            "n_schur_applies": int(n_schur_applies["count"]),
            "ci_inner_solver": ci_inner_solver,
            "ci_inner_stats": dict(inner_stats), **hoo_diag}

    if verbose:
        print("  [schur] now final z_C solve (adaptive high-m correction vector)",
              flush=True)
    # --- recover z_C = H_CC^{-1}(b_C - H_CO z_kappa) ---
    hco_zk = obj.H_CO_apply_mps(z_kappa)
    rhs_C = [
        obj._combine_mps([(1.0, b_ci[i]), (-1.0, hco_zk[i])],
                         tag=obj._new_tag(f"SCHUR-RHSC{i}"))
        for i in range(len(b_ci))
    ]
    if verbose:
        print("  [schur] final z_C solve (adaptive high-m correction vector)...",
              flush=True)
    z_C = None
    if ckpt is not None and loaded is not None and loaded.ci_ref:
        z_C = _RDR.load_ci_mps(obj, loaded.ci_ref)
        if z_C is not None:
            ckpt_diag["ci_reloaded_from_checkpoint"] = True
    if z_C is None:
        _ckpt_guard("final_ci", kappa=z_packed)
        _t_fci = _time.perf_counter()
        z_C = Hcc_inv_final(rhs_C)
        _bank_tail_cost("final_ci", _time.perf_counter() - _t_fci)
        if ckpt is not None:
            ckpt.set_ci_ref(_RDR.persist_ci_mps(
                obj, z_C, tag_prefix=f"CKPT-S{state}"))
            ckpt.save(stage="zc_done", kappa=z_packed)

    from cp_dmrg_response_mps_krylov import MPSKrylovVector
    z = MPSKrylovVector(obj, z_kappa, z_C, label=f"SCHUR-Z{state}")

    # --- true residual against the GLOBAL operator (the correctness arbiter) ---
    _ckpt_guard("true_residual", kappa=z_packed)
    _t_arb = _time.perf_counter()
    az = obj.matvec_mps(z)
    _bank_tail_cost("true_residual", _time.perf_counter() - _t_arb)
    r_kappa = obj._canonical_kappa(b_kappa - obj._canonical_kappa(az.kappa))
    r_ci = [
        obj._combine_mps([(1.0, b_ci[i]), (-1.0, az.ci_mps[i])],
                         tag=obj._new_tag(f"SCHUR-RES{i}"))
        for i in range(len(b_ci))
    ]
    res_norm = float(np.sqrt(
        np.sum(pack(r_kappa) ** 2)
        + sum(max(obj._mps_overlap(r, r), 0.0) for r in r_ci)
    ))
    b_norm = float(np.sqrt(
        np.sum(pack(b_kappa) ** 2)
        + sum(max(obj._mps_overlap(c, c), 0.0) for c in b_ci)
    ))
    rel_res = res_norm / max(b_norm, 1.0e-30)
    resid_tol = (float(residual_tol) if residual_tol is not None
                 else max(10.0 * orb_tol, 1.0e-8))
    info = 0 if rel_res < resid_tol else 1
    meta = {
        "method": "sweep_schur",
        "orb_dim": int(n_orb),
        "orb_gmres_info": int(orb_info),
        "orb_preconditioning": orb_preconditioning,
        "schur_applies": int(n_schur_applies["count"]),
        "true_residual_rel": rel_res,
        "residual_tol_used": resid_tol,
        # --- inner CI-solve settings as RESOLVED (certificate metadata) ---
        "hcc_weight_scaling": bool(hcc_weight_scaling),
        "ci_inner_solver": ci_inner_solver,
        "ci_thrds": (list(ci_thrds_used) if ci_thrds_used is not None
                     else "block2-default"),
        "ci_cr_rtol": (float(ci_cr_rtol_used)
                       if ci_inner_solver != "multiply" else None),
        "ci_cr_max_iter": (int(ci_cr_max_iter)
                           if ci_inner_solver != "multiply" else None),
        "ci_proj_all_roots": bool(ci_proj_all_roots),
        "ci_normalize_rhs": bool(ci_normalize_rhs),
        "proj_weight": float(proj_weight),
        "ci_solver_type": str(solver_type),
        "ci_sweeps": int(ci_sweeps),
        "ci_tol": float(ci_tol),
        "ci_m_loop": (int(ci_m_loop) if ci_m_loop is not None else None),
        "ci_loop_effective_compression_M": (
            min(int(ci_m_loop), int(obj._m_compress))
            if ci_m_loop is not None and obj._m_compress is not None
            else ci_m_loop if ci_m_loop is not None else obj._m_compress),
        "ci_schedule_final": (list(ci_schedule_final)
                              if ci_schedule_final is not None else None),
        "m_compress": (int(obj._m_compress)
                       if getattr(obj, "_m_compress", None) is not None
                       else None),
        "combine_zero_safe": bool(getattr(obj, "_mps_combine_zero_safe",
                                          False)),
        "ci_inner_stats": dict(inner_stats),
    }
    meta.update(hoo_diag)
    meta.update(ckpt_diag)
    if ckpt is not None:
        ckpt.set_final({"true_residual_rel": rel_res, "info": int(info),
                        "orb_iters": int(_gm["it"]),
                        "schur_applies": int(n_schur_applies["count"])})
        ckpt.save(stage="final", kappa=z_packed)
        meta["checkpoint"] = ckpt.report()
    return z_kappa, z_C, info, meta
