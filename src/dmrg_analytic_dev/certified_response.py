"""A posteriori certificate for a solved CP-DMRG-CASSCF response vector.

The response solvers (global MPS-Krylov ``solve_mps`` and the sweep-localized
``solve_state_sweep_schur``) already accept a solution only after checking the
*true* residual ``||b - A z|| / ||b||`` of the projected coupled-perturbed
equation -- not the (optimistic) projected Arnoldi residual, which lossy MPS
addition makes unreliable.  This module collects that check, together with the
solution's bond dimension and its leakage out of the reference-root space, into
a single object that can be serialized next to every gradient/NAC result.

The certificate records a newly evaluated full-equation residual, as distinct
from an inner recurrence residual. MPS operator applications and residual
assembly are themselves approximate: their unbounded errors prevent treating
this number alone as a rigorous derivative-error bound. For an exact fixed
linear operator, a solution-error bound would additionally require its smallest
nonzero singular value. Finite-M reference/model errors and reapplication
sensitivity require separate checks. No solver behaviour is changed here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np


@dataclass
class ResponseCertificate:
    """A posteriori certificate for one accepted response solution."""

    state: int
    solver: str
    converged: bool
    rhs_norm: float
    true_residual_norm: float
    true_residual_relative: float
    residual_tol: float
    orbital_dim: int
    response_bond_dim: int
    root_projector_leakage: Optional[float]
    wall_s: Optional[float] = None
    extra: dict = field(default_factory=dict)

    def health(self, *, leakage_tol: float = 1.0e-6):
        """Self-diagnosing PASS/WARN/FAIL verdict for this response solve.

        Wraps :func:`system_diagnostics.assess_point` so a user can read the
        certificate and tell whether the solve is trustworthy (converged, true
        residual within tolerance, root-projector leakage small) without knowing
        the answer in advance.  Imported lazily to keep this module standalone.
        """
        from system_diagnostics import assess_point
        return assess_point(
            response_converged=bool(self.converged),
            response_true_residual_rel=self.true_residual_relative,
            response_residual_tol=self.residual_tol,
            root_projector_leakage=self.root_projector_leakage,
            leakage_tol=leakage_tol,
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        try:
            d["health"] = self.health().to_dict()
        except Exception:  # never let diagnostics break serialization
            pass
        return d


def _orbital_dim(obj, z) -> int:
    """Number of independent orbital-rotation parameters in the solution."""
    try:
        return int(obj.mc.pack_uniq_var(obj._canonical_kappa(z.kappa)).size)
    except Exception:
        return int(np.asarray(z.kappa).size)


def _response_bond_dim(z) -> int:
    bond = 0
    for m in getattr(z, "ci_mps", []) or []:
        try:
            bond = max(bond, int(m.info.bond_dim))
        except Exception:
            continue
    return int(bond)


def _root_projector_leakage(obj, z) -> Optional[float]:
    """Largest overlap of the response active-space block with any reference
    root.  The CP response lives in the complement of the reference roots, so a
    well-converged, well-projected solution has leakage near zero; a growing
    value flags loss of orthogonality (e.g. near a root crossing)."""
    states = getattr(obj, "_state_mps", None)
    ci = getattr(z, "ci_mps", None)
    if not states or not ci:
        return None
    worst = 0.0
    seen = False
    for comp in ci:
        if comp is None:
            continue
        for root in states:
            try:
                overlap = abs(float(obj._mps_overlap(root, comp)))
                if not np.isfinite(overlap):
                    return None
                worst = max(worst, overlap)
                seen = True
            except Exception:
                return None
    return worst if seen else None


def certify_response(
    obj,
    z,
    *,
    state: int,
    tol: float,
    solver: str,
    rhs=None,
    rhs_kind: str = "grad",
    nac_pair=None,
    project: bool = True,
    wall_s: Optional[float] = None,
    leakage_tol: float = 1.0e-6,
    check_leakage: bool = True,
    extra: Optional[dict] = None,
    residual_out: Optional[dict] = None,
    residual_direction: str = 'fitted',
    exact_import_validation: bool = True,
) -> ResponseCertificate:
    """Build the certificate for an accepted response solution ``z``.

    Recomputes the explicit residual ``b - A z`` against the global coupled
    operator (``obj.matvec_mps``). A fresh measurement can disagree with an
    earlier acceptance because MPS applications and additions are approximate;
    callers must use this returned certificate rather than an inherited flag.

    The right-hand side must be the one the solver targeted.  When ``rhs`` is not
    supplied it is rebuilt here: a state gradient RHS for ``rhs_kind="grad"`` or
    the interstate RHS for ``rhs_kind="nac"`` (with ``nac_pair=(I, J)``).  The
    solvers project the RHS out of the reference-root space before solving, so by
    default the RHS is projected the same way here; projection is idempotent, so
    passing an already-projected RHS is harmless.
    """
    state = int(state)
    if rhs_kind not in {"grad", "nac"}:
        raise ValueError("rhs_kind must be 'grad' or 'nac'")
    if residual_direction not in {'fitted', 'exact_normalized'}:
        raise ValueError('Unknown residual direction mode')
    if not np.isfinite(tol) or tol <= 0 or not np.isfinite(leakage_tol) or leakage_tol <= 0:
        raise ValueError("Certificate tolerances must be positive and finite")
    if rhs is None:
        if rhs_kind == "nac":
            if nac_pair is None:
                raise ValueError("rhs_kind='nac' requires nac_pair=(I, J)")
            rhs = obj.build_rhs_nac_mps(tuple(int(s) for s in nac_pair))
        else:
            rhs = obj.build_rhs_mps(state)
    if project:
        rhs, _ = obj.project_vector_ci_mps(rhs, label="CERT-RHS-PROJ", mode="all")
    if residual_direction == 'exact_normalized':
        from exact_direction import stable_rhs_norm
        rhs_norm, rhs_arithmetic = stable_rhs_norm(
            obj, rhs, validate_import=exact_import_validation)
    else:
        rhs_norm = float(rhs.norm())
    image = obj.matvec_mps(z)
    norm_mode = getattr(obj, '_certificate_norm_mode', 'fitted')
    if norm_mode not in {'fitted', 'direct_sum'}:
        raise ValueError('Unknown certificate residual norm mode')
    if residual_direction == 'exact_normalized':
        if norm_mode != 'direct_sum':
            raise ValueError('Exact residual directions require the direct-sum certificate')
        from exact_direction import exact_residual_direction
        r_norm, resid, arithmetic = exact_residual_direction(
            obj, rhs, image, return_vector=residual_out is not None,
            validate_import=exact_import_validation)
        arithmetic['rhs_norm_arithmetic'] = rhs_arithmetic
    else:
        resid = rhs.add_scaled(image, -1.0, label=f"CERT-RES{state}")
        fitted_norm = float(resid.norm())
        r_norm = fitted_norm
        arithmetic = {'mode': norm_mode, 'fitted_residual_norm': fitted_norm}
    if norm_mode == 'direct_sum' and residual_direction == 'fitted':
        # An MPS fit to b - A z can discard part of a small defect. Measure
        # that difference with untruncated block-sparse sums and QR instead.
        # This controls subtraction only; b and A z are still fitted MPSs.
        from mps_combination_norm import native_sum_norm
        if len(rhs.ci_mps) != len(image.ci_mps) or not rhs.ci_mps:
            raise ValueError('Residual CI components are missing or mismatched')
        slots = [native_sum_norm(obj, [(1.0, b), (-1.0, a)],
                    max_storage_bytes=obj._certificate_norm_max_bytes)
                 for b, a in zip(rhs.ci_mps, image.ci_mps)]
        orbital_norm = float(np.linalg.norm(obj.mc.pack_uniq_var(rhs.kappa - image.kappa)))
        components = np.asarray([orbital_norm] + [s['norm'] for s in slots])
        if not np.isfinite(components).all() or np.any(components < 0):
            raise FloatingPointError('Invalid untruncated residual norm')
        r_norm = float(np.linalg.norm(components))
        arithmetic.update(orbital_residual_norm=orbital_norm, ci_slots=slots,
            direct_sum_max_tensor_bytes=obj._certificate_norm_max_bytes,
            scope='Untruncated subtraction of supplied fitted RHS/operator image; not an error bound on their construction.')
    if residual_direction == 'exact_normalized':
        # A denominator floor can falsely accept a defect larger than a tiny
        # nonzero RHS. Only literal zero has a separate definition here.
        rel = r_norm / rhs_norm if rhs_norm > 0.0 else (0.0 if r_norm == 0.0 else float('inf'))
    else:
        rel = r_norm / max(rhs_norm, 1.0e-300)
    # Optional reuse by defect-correction algorithms avoids a second expensive
    # matvec. This is the actual residual just measured, not a recurrence.
    if residual_out is not None:
        residual_out['vector'] = resid
        residual_out['vector_is_fitted'] = residual_direction == 'fitted'
        residual_out['vector_is_normalized'] = residual_direction == 'exact_normalized' and r_norm > 0.0
        residual_out['norm_mode'] = norm_mode
        residual_out['certified_norm'] = r_norm

    leakage = _root_projector_leakage(obj, z) if check_leakage else None
    norms_valid = np.isfinite([rhs_norm, r_norm, rel]).all() and min(rhs_norm, r_norm, rel) >= 0
    leakage_valid = not check_leakage or (leakage is not None and leakage < leakage_tol)
    converged = bool(norms_valid and rel < tol and leakage_valid)

    from response_contract import operator_contract
    return ResponseCertificate(
        state=state,
        solver=str(solver),
        converged=converged,
        rhs_norm=rhs_norm,
        true_residual_norm=r_norm,
        true_residual_relative=rel,
        residual_tol=float(tol),
        orbital_dim=_orbital_dim(obj, z),
        response_bond_dim=_response_bond_dim(z),
        root_projector_leakage=leakage,
        wall_s=wall_s,
        extra={**dict(extra or {}), 'residual_arithmetic': arithmetic,
            'operator_contract': operator_contract(obj),
            'reference_residual_refinement': list(getattr(obj, 'reference_residual_refinement', [])), **(
            {'reference_roots': dict(obj.reference_root_certificate)}
            if getattr(obj, 'reference_root_certificate', None) is not None else {}
        )},
    )
