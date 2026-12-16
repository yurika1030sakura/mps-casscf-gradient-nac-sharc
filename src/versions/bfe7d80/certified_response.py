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
    rhs_norm = float(rhs.norm())
    resid = rhs.add_scaled(obj.matvec_mps(z), -1.0, label=f"CERT-RES{state}")
    r_norm = float(resid.norm())
    rel = r_norm / max(rhs_norm, 1.0e-300)
    # Optional reuse by defect-correction algorithms avoids a second expensive
    # matvec. This is the actual residual just measured, not a recurrence.
    if residual_out is not None:
        residual_out['vector'] = resid

    leakage = _root_projector_leakage(obj, z) if check_leakage else None
    norms_valid = np.isfinite([rhs_norm, r_norm, rel]).all() and min(rhs_norm, r_norm, rel) >= 0
    leakage_valid = not check_leakage or (leakage is not None and leakage < leakage_tol)
    converged = bool(norms_valid and rel < tol and leakage_valid)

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
        extra=dict(extra or {}),
    )
