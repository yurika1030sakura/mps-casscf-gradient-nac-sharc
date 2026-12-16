"""MPS-Krylov backend for CP-DMRG-CASSCF response.

This module keeps the CI-response vectors in block2 MPS form during the
Krylov iteration:

* orbital variables are still dense NumPy arrays, because their dimension is
  small and independent of the determinant Hilbert space;
* CI Krylov vectors are MPS objects;
* Arnoldi orthogonalization uses MPS overlaps;
* linear combinations use ``DMRGDriver.addition`` and are compressed/fitted by
  block2;
* small-CAS validation helpers can still convert FCI vectors to MPS so the
  implementation can be compared against the established FCI backend.

The response RHS, Krylov CI vectors, Hessian-vector products, and post-solve
Lagrange nuclear derivative assembly are represented in MPS form, so the
active-space response vector is not stored as a determinant ndarray.  Exact
small-active-space tests compare this backend against the FCI response path;
large-active-space runs use the same MPS operations without an FCI reference.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import count
import time

import numpy as np

from cp_dmrg_response_mps import CPDMRGCASSCFResponseMPS
from mps_lagrange_assembly import (
    Lci_dot_dgci_dx_from_tdm,
    Lorb_dot_dgorb_dx_from_rdms,
)
from response_timing_log import TimingLog
from single_site_sigma import single_site_sigma_mps_native, site_tensor_to_fci
from site_replacement_density import (
    _block2_trans_rdm12_to_pyscf,
    _prepare_trans_npdm_mps,
    fci_to_mps_via_csf,
    transition_rdm_site_replacement_mps,
)


class ResponseBudgetExceeded(RuntimeError):
    """Raised when a response solve exceeds its wall-clock budget.

    Carries the best-available residual so the driver can record an honest
    certificate-flagged (non-converged) result instead of hanging. This is the
    graceful-degradation path for near-degenerate / ill-conditioned systems where
    the response is genuinely singular (small sigma_min) and no iterative solve
    will converge within any reasonable budget.
    """

    def __init__(self, message: str, *, residual: float | None = None,
                 niter: int = 0):
        super().__init__(message)
        self.residual = residual
        self.niter = int(niter)


def relative_residual_target(rhs_norm: float, tol: float) -> float:
    """Absolute residual target corresponding to ``||r||/||b|| <= tol``.

    Keeping this conversion in one tested helper prevents an accidental
    absolute-tolerance shortcut from making small physical right-hand sides
    appear converged while their relative residual is still large.
    """
    rhs_norm = float(rhs_norm)
    tol = float(tol)
    if not np.isfinite(rhs_norm) or rhs_norm < 0.0:
        raise ValueError("rhs_norm must be finite and non-negative")
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tol must be finite and positive")
    return tol * rhs_norm


@dataclass
class MPSKrylovVector:
    """Mixed orbital/MPS vector used by the Arnoldi solver."""

    owner: "CPDMRGCASSCFResponseMPSKrylov"
    kappa: np.ndarray
    ci_mps: list
    label: str = "V"

    def inner(self, other: "MPSKrylovVector") -> float:
        return self.owner.vector_inner(self, other)

    def norm(self) -> float:
        return float(np.sqrt(max(self.inner(self), 0.0)))

    def scaled(self, scalar: float, label: str = "S") -> "MPSKrylovVector":
        return self.owner.vector_linear_combination([(float(scalar), self)], label=label)

    def add_scaled(
        self,
        other: "MPSKrylovVector",
        scalar: float,
        label: str = "A",
    ) -> "MPSKrylovVector":
        return self.owner.vector_linear_combination(
            [(1.0, self), (float(scalar), other)], label=label,
        )


class CPDMRGCASSCFResponseMPSKrylov(CPDMRGCASSCFResponseMPS):
    """CP response class with MPS-valued CI Krylov vectors.

    It does not call SciPy GMRES, because SciPy requires a flat dense vector.
    The local Arnoldi implementation stores each basis vector as
    :class:`MPSKrylovVector` and uses block2 MPS operations for the active-space
    component.
    """

    def __init__(self, mc, driver, mpo_active, *, mps_states=None,
                 weights=None, m_compress=None, sz_scratch_root=None,
                 backend: str = "freitag_reiher", mps_fit_sweeps: int = 10,
                 mps_fit_tol: float = 1.0e-10, mps_only: bool = False,
                 mps_fit_cutoff: float = 0.0,
                 mps_fit_rank_policy: str = "input",
                 mps_addition_method: str = "native",
                 mps_svd_max_storage_bytes: int = 2**27,
                 reference_residual_mode: str = "difference",
                 reference_residual_fit: str = "legacy",
                 reference_residual_svd_sweeps: int = 20,
                 reference_residual_svd_tol: float = 1e-18,
                 certificate_norm_mode: str = "fitted",
                 certificate_norm_max_bytes: int = 2**30,
                 phase_ci_list=None, initial_guess: str = "zero",
                 initial_guess_sweeps: int = 4,
                 initial_guess_tol: float = 1.0e-6,
                 initial_guess_proj_weight: float = 20.0,
                 linear_solver: str = "gmres"):
        mps_fit_rank_policy = str(mps_fit_rank_policy).strip().lower()
        if mps_fit_rank_policy not in {"input", "response"}:
            raise ValueError("mps_fit_rank_policy must be 'input' or 'response'")
        mps_addition_method = str(mps_addition_method).strip().lower()
        if mps_addition_method not in {"native", "svd_round"}:
            raise ValueError("mps_addition_method must be 'native' or 'svd_round'")
        if mps_addition_method == "svd_round" and (mps_fit_rank_policy != "response" or mps_fit_cutoff != 0.):
            raise ValueError("SVD addition requires response rank and cutoff0")
        if (isinstance(mps_svd_max_storage_bytes, bool)
                or not isinstance(mps_svd_max_storage_bytes, (int, np.integer))
                or mps_svd_max_storage_bytes <= 0):
            raise ValueError("mps_svd_max_storage_bytes must be a positive integer")
        reference_residual_mode = str(reference_residual_mode).strip().lower()
        if reference_residual_mode not in {"difference", "shifted"}:
            raise ValueError("reference_residual_mode must be 'difference' or 'shifted'")
        from reference_residual_fit import validate_settings
        validate_settings(reference_residual_fit, reference_residual_svd_sweeps, reference_residual_svd_tol)
        if reference_residual_fit == 'svd_refine' and (reference_residual_mode != 'shifted' or mps_fit_rank_policy != 'response' or mps_fit_cutoff != 0.):
            raise ValueError('SVD refinement requires shifted residuals, response-rank fitting and cutoff0')
        self._reference_residual_fit = reference_residual_fit
        self._reference_residual_svd_sweeps = int(reference_residual_svd_sweeps)
        self._reference_residual_svd_tol = float(reference_residual_svd_tol)
        self.reference_residual_refinement = []
        if certificate_norm_mode not in {"fitted", "direct_sum"}:
            raise ValueError("certificate_norm_mode must be 'fitted' or 'direct_sum'")
        if (isinstance(certificate_norm_max_bytes, bool)
                or not isinstance(certificate_norm_max_bytes, (int, np.integer))
                or certificate_norm_max_bytes <= 0):
            raise ValueError("certificate_norm_max_bytes must be a positive integer")
        self._certificate_norm_mode = certificate_norm_mode
        self._certificate_norm_max_bytes = int(certificate_norm_max_bytes)
        if not np.isfinite(mps_fit_cutoff) or mps_fit_cutoff < 0:
            raise ValueError('MPS fitting cutoff must be finite and nonnegative')
        if mps_only:
            self.backend = backend
            self.mc = mc
            self.mol = mc.mol
            self.mf = mc._scf
            self.mo_coeff = mc.mo_coeff
            self.ncore = mc.ncore
            self.ncas = mc.ncas
            self.nmo = mc.mo_coeff.shape[1]
            nelec = mc.nelecas
            if isinstance(nelec, (tuple, list)):
                self.nelec = (int(nelec[0]), int(nelec[1]))
            else:
                self.nelec = (
                    int(nelec) // 2 + int(nelec) % 2,
                    int(nelec) // 2,
                )
            if mps_states is None:
                if not hasattr(mc.fcisolver, "_kets") or mc.fcisolver._kets is None:
                    raise ValueError(
                        "mps_only=True requires explicit mps_states or a "
                        "fcisolver with populated _kets."
                    )
                mps_states = list(mc.fcisolver._kets)
            self.ci_list = [None] * len(mps_states)
            self.nstates = len(mps_states)
            if weights is None:
                weights = np.ones(self.nstates) / self.nstates
            self.weights = np.asarray(weights)
            self._driver_su2 = driver
            self._mpo_active = mpo_active
            self._mps_states = list(mps_states)
            self._m_compress = (
                int(m_compress) if m_compress is not None
                else max(int(m.info.bond_dim) for m in self._mps_states)
            )
            import block2 as _block2
            self._su2_frame = _block2.Global.frame
            self._sz_frame = self._su2_frame
            self._driver_sz = None
            self._sz_scratch = None
            self._h_op_cache = None
            self._nrot_cache = None
            self._eris_cache = None
        else:
            super().__init__(
                mc, driver, mpo_active, mps_states=mps_states,
                weights=weights, m_compress=m_compress,
                sz_scratch_root=sz_scratch_root, backend=backend,
            )
        self._mps_fit_sweeps = int(mps_fit_sweeps)
        self._mps_fit_tol = float(mps_fit_tol)
        # An absolute density-matrix cutoff can erase a tiny response vector
        # even with ample bond capacity. Keep the requested rank cap, but use
        # no amplitude-dependent deletion by default. 1e-24 reproduces the
        # historical block2 setting for explicit legacy reapplications.
        self._mps_fit_cutoff = float(mps_fit_cutoff)
        # 'input' preserves historical fitting capacity. 'response' explicitly
        # allows MPO products and sums to grow up to the current response rank.
        # A post-fit compression cap alone cannot request this growth.
        self._mps_fit_rank_policy = mps_fit_rank_policy
        # The native path remains the default. This experimental option changes
        # only two-term addition, never the certificate metric or MPO multiply.
        self._mps_addition_method = mps_addition_method
        self._mps_svd_max_storage_bytes = int(mps_svd_max_storage_bytes)
        self._svd_addition_stats = dict(calls=0, exact_zero_results=0,
            max_discarded_norm=0., max_direct_sum_bytes=0, max_output_rank=0)
        self._reference_residual_mode = reference_residual_mode
        # Zero-safe MPS additions (see _combine_mps): order terms largest
        # first and drop negligible ones so a block2 addition fit is never
        # initialized from a zero-norm MPS (an ALS fixed point for
        # n_sites > 2 that silently annihilates the sum).  False restores the
        # historic first-term initialization for regression pins.
        self._mps_combine_zero_safe = True
        self._initial_guess = str(initial_guess).strip().lower()
        self._initial_guess_sweeps = int(initial_guess_sweeps)
        self._initial_guess_tol = float(initial_guess_tol)
        self._initial_guess_proj_weight = float(initial_guess_proj_weight)
        self._linear_solver = str(linear_solver).strip().lower()
        # Robustness guards for near-degenerate / ill-conditioned response systems
        # (e.g. FCI-accessible near-degenerate polyenes, or geometries approaching a
        # conical intersection in dynamics). A singular response makes the Krylov
        # residual stagnate; without a guard the solver runs to max_iter accumulating
        # untruncated Krylov vectors and the downstream Lagrangian assembly then grinds
        # for hours on the bloated multiplier MPS. The stagnation guard breaks early
        # when the residual stops improving; the optional wall budget is a hard ceiling.
        # Both are conservative: a well-conditioned solve converges (hits tol) long
        # before the stagnation window elapses, so normal runs are unaffected.
        self._stagnation_window = 15    # consecutive iters with < rtol improvement -> stop
        self._stagnation_rtol = 1.0e-2  # "improvement" = residual drop by >= 1%
        self._stagnation_min_iter = 8   # never stagnation-break before this many iters
        self._wall_budget_s = None      # optional hard wall-clock ceiling for a solve
        self._tag_counter = count()
        # Different response objects can share one driver/scratch directory
        # (for example a higher-M reapplication). Counters alone then collide.
        from uuid import uuid4
        self._tag_namespace = uuid4().hex[:12]
        self._identity_mpo = None
        self._zero_state_mps_cache = {}
        self._mps_hcc_mpo = None
        self._phase_ci_list = phase_ci_list
        from reference_stationarity import validate_stored_mps_layout, certify_stored_mps_roots
        validate_stored_mps_layout(self._mps_states, expected_sites=self.ncas,
                                   expected_target=self._driver_su2.target)
        # Native contractions and fits can move an input MPS's canonical
        # center and update its on-disk tensors. A copied Python list still
        # shares those mutable objects with the CASSCF solver and other
        # response owners (e.g. a higher-rank reapplication). Give this owner
        # private native roots before phase alignment or any contractions.
        self._mps_states = [
            self._copy_mps(root, tag=self._new_tag(f"OWNED-REFERENCE-{i}"))
            for i, root in enumerate(self._mps_states)
        ]
        self._state_mps = self._build_phase_aligned_state_mps()
        # Live CASSCF roots can arrive here without ever passing through the
        # frozen-reference loader. Validate the actual response basis as well.
        with self._use_su2_frame():
            root_check = certify_stored_mps_roots(
                self._driver_su2, self._state_mps,
                expected_sites=self.ncas, expected_target=self._driver_su2.target,
            )
        self.reference_root_certificate = {
            'passed': True, 'roots': len(self._state_mps),
            'norm_error': root_check['norm_error'],
            'orthogonality_error': root_check['orthogonality_error'],
            'norm_tolerance': root_check['norm_tolerance'],
            'orthogonality_tolerance': root_check['orthogonality_tolerance'],
            'scope': 'Stored reference overlaps only; not eigenstate or orbital stationarity.',
        }
        self._hci0_mps_cache = None
        self._corr_mps_cache = None
        self._eci0_mps_cache = None
        self._state_transition_rdm_cache = {}
        self._timings = {}
        # Structured per-stage wall-time / peak-RSS log for the cost-breakdown
        # tables. Enabled by setting DMRG_RESPONSE_TIMING=1 in the environment;
        # inert (zero overhead) otherwise so production calls are unaffected.
        import os as _os
        self.timing = TimingLog(
            enabled=_os.environ.get("DMRG_RESPONSE_TIMING", "") not in ("", "0"),
            label=type(self).__name__,
        )
        # When set, GMRES/BiCGSTAB residual histories are printed live. Off by
        # default; the residual trace is still recorded in self.timing.
        self._verbose_solver = (
            _os.environ.get("DMRG_RESPONSE_VERBOSE", "") not in ("", "0")
        )
        self._hcc_shifted_mpo_cache = {}
        self._gmres_recycle_cache = None
        # Fingerprint of (mo_coeff, nuclear geometry) at which the geometry
        # caches were built; used to refuse silent reuse of a stale cache when
        # the object is carried to a new geometry without invalidation.
        self._geom_fingerprint = None

    def _is_cached_zero_mps(self, state: int, mps) -> bool:
        return self._zero_state_mps_cache.get(int(state)) is mps

    def _add_timing(self, key: str, seconds: float) -> None:
        self._timings[key] = self._timings.get(key, 0.0) + float(seconds)

    def _reset_timing(self) -> None:
        self._timings = {}

    # ------------------------------------------------------------------
    # Basic MPS helpers
    # ------------------------------------------------------------------

    def _new_tag(self, prefix: str) -> str:
        return f"KRY-{self._tag_namespace}-{prefix}-{next(self._tag_counter)}"

    def _identity(self):
        if self._identity_mpo is None:
            with self._use_su2_frame():
                self._identity_mpo = self._driver_su2.get_identity_mpo()
        return self._identity_mpo

    def _canonical_kappa(self, kappa: np.ndarray) -> np.ndarray:
        """Project a full antisymmetric orbital matrix to PySCF's uniq-var space."""
        packed = self.mc.pack_uniq_var(np.asarray(kappa))
        if packed.size == 0:
            return np.zeros((self.nmo, self.nmo))
        return self.mc.unpack_uniq_var(packed)

    def _copy_mps(self, mps, tag: str):
        with self._use_su2_frame():
            return self._driver_su2.copy_mps(mps, tag=tag)

    def _mps_overlap(self, bra, ket) -> float:
        if getattr(self, "_cleanup_private_overlap_copies", False):
            from owned_overlap import owned_overlap
            return owned_overlap(self, bra, ket)
        # Native expectation moves its private bra toward the ket center but
        # does not normalize a left-S fusion first. Own and normalize both
        # operands so mixed-center overlaps retain Hermitian symmetry.
        with self._use_su2_frame():
            private_bra = self._copy_mps(bra, self._new_tag("SAFE-OV-BRA"))
            private_ket = self._copy_mps(ket, self._new_tag("SAFE-OV-KET"))
            private_bra, _ = self._driver_su2.adjust_mps(private_bra, dot=1)
            private_ket, _ = self._driver_su2.adjust_mps(private_ket, dot=1)
            return float(
                self._driver_su2.expectation(
                    private_bra, self._identity(), private_ket, iprint=0,
                )
            )

    def _scale_mps(self, mps, scalar: float, tag: str):
        from mps_linear_algebra import scale_mps_exact
        with self._use_su2_frame():
            return scale_mps_exact(self._driver_su2, mps, scalar, tag=tag)

    def _zero_like(self, ref_mps, tag: str):
        return self._scale_mps(ref_mps, 0.0, tag=tag)

    def _combine_mps(self, terms, tag: str):
        """Combine MPS objects using native fits or opt-in fixed-M SVD rounding.

        ZERO-SAFETY (load-bearing for correctness, not just cost): block2's
        addition fit is initialized from the FIRST term's MPS, and a
        zero-norm MPS is a fixed point of the ALS sweeps for n_sites > 2
        (zero site tensors give zero environments), so
        ``combine([(1, zero), (1, a)])`` silently returns ~0 while
        ``combine([(1, a), (1, zero)])`` is exact.  Cached zero MPS slots are
        first-class citizens in the response algebra (every non-target RHS
        slot is one), so with ``self._mps_combine_zero_safe`` (default True)
        the terms are ordered largest ``|coeff|*norm`` first and terms below
        1e-12 of the largest are dropped (far below the 1e-10 fit tolerance),
        at the cost of one extra overlap per term.  If every term has zero
        norm the plain path is kept: a zero result is exact for a
        zero-initialized fit.  Setting the attribute False restores the
        historic behavior (used only by disease-pin regression tests).
        """
        if not terms:
            raise ValueError('An MPS combination requires at least one source')
        if any(not np.isfinite(float(c)) for c, _m in terms):
            raise ValueError('MPS coefficients must be finite')
        # An absolute coefficient cutoff breaks homogeneity: a small scalar
        # multiplying a large-norm MPS may still be a significant contribution.
        filtered = [(float(c), m) for c, m in terms if float(c) != 0.0]
        if not filtered:
            ref = terms[0][1]
            filtered = [(0.0, ref)]
        if getattr(self, "_mps_combine_zero_safe", True) and len(filtered) > 1:
            weighted = []
            for c, m in filtered:
                n = float(np.sqrt(max(self._mps_overlap(m, m), 0.0)))
                weighted.append((abs(c) * n, c, m))
            wmax = max(w for w, _c, _m in weighted)
            if wmax > 0.0:
                kept = [(w, c, m) for w, c, m in weighted
                        if w > 1.0e-12 * wmax]
                kept.sort(key=lambda t: -t[0])
                filtered = [(c, m) for _w, c, m in kept]

        def add_two(ca, ma, cb, mb, out_tag):
            output_scale = None
            if (getattr(self, "_mps_combine_zero_safe", True)
                    and any(0.0 < abs(c) < 1.0e-12 for c in (ca, cb))):
                # block2 constructs scalar identity MPOs for ca and cb. Tiny
                # absolute weights can disappear there even with cutoff=0.
                # Normalize only for these small scalar weights. This is an
                # algebraically equivalent change of units, never a pruning
                # or convergence threshold. Ordinary fits retain their scale.
                na = float(np.sqrt(max(self._mps_overlap(ma, ma), 0.0)))
                nb = float(np.sqrt(max(self._mps_overlap(mb, mb), 0.0)))
                output_scale = max(abs(ca) * na, abs(cb) * nb)
                if not np.isfinite([na, nb, output_scale]).all():
                    raise ValueError('Nonfinite MPS combination amplitude')
                if output_scale == 0.0:
                    return self._zero_like(ma, out_tag)
                if na == 0.0 or ca == 0.0:
                    return self._scale_mps(mb, cb, out_tag)
                if nb == 0.0 or cb == 0.0:
                    return self._scale_mps(ma, ca, out_tag)
                ma = self._scale_mps(ma, 1.0 / na, self._new_tag('ADD-UNIT-A'))
                mb = self._scale_mps(mb, 1.0 / nb, self._new_tag('ADD-UNIT-B'))
                ca, cb = ca * na / output_scale, cb * nb / output_scale
            working_tag = (self._new_tag('ADD-UNIT-OUT')
                           if output_scale is not None else out_tag)
            method = str(getattr(self, '_mps_addition_method', 'native')).strip().lower()
            # Preserve the original native copy/cap ordering exactly. The SVD
            # lane owns its output allocation and has no initial fitted bra.
            bra = self._copy_mps(ma, working_tag) if method == 'native' else None
            bd = max(int(ma.info.bond_dim), int(mb.info.bond_dim),
                     int(bra.info.bond_dim) if bra is not None else 0)
            # Historical policy caps input capacity. The opt-in response
            # policy also permits growth, including during higher-rank checks.
            if self._m_compress is not None:
                if getattr(self, "_mps_fit_rank_policy", "input") == "response":
                    bd = int(self._m_compress)
                else:
                    bd = min(bd, int(self._m_compress))
            if method == 'svd_round':
                if (getattr(self, '_mps_fit_rank_policy', 'input') != 'response'
                        or getattr(self, '_mps_fit_cutoff', 0.) != 0.):
                    raise ValueError('SVD addition requires response rank and cutoff0')
                refs = getattr(self, '_state_mps', None)
                if not refs:
                    refs = getattr(self, '_mps_states', None)
                if not refs or len({int(r.dot) for r in refs}) != 1:
                    raise ValueError('SVD addition requires consistent reference-projector layouts')
                required_dot = int(refs[0].dot)
                from mps_svd_rounding import round_native_sum
                answer = round_native_sum(self, [(ca, ma), (cb, mb)],
                    tag=working_tag, required_dot=required_dot,
                    max_bond_dimension=bd,
                    max_storage_bytes=self._mps_svd_max_storage_bytes,
                    measure_error=False)
                if answer.exact_zero:
                    # Scaling an exact zero preserves its source layout. Do
                    # not return an operand-dot1 zero to dot2 projectors (or
                    # vice versa); no zero-state gauge sweep is assumed safe.
                    if int(ma.dot) != required_dot:
                        raise ValueError('SVD zero result source dot differs from reference projectors')
                    bra = self._zero_like(ma, working_tag)
                    if int(bra.dot) != required_dot:
                        raise ValueError('SVD zero result changed the required projector dot')
                else:
                    bra = answer.state
                stats = self._svd_addition_stats
                stats['calls'] += 1
                stats['verified_svd_fallbacks'] = stats.get('verified_svd_fallbacks', 0) + len(answer.metadata.get('svd_fallbacks', []))
                stats['exact_zero_results'] += int(answer.exact_zero)
                stats['max_discarded_norm'] = max(stats['max_discarded_norm'],
                    answer.metadata.get('discarded_root_sum_square_original_scale', 0.)
                    * (abs(output_scale) if output_scale is not None else 1.))
                stats['max_direct_sum_bytes'] = max(stats['max_direct_sum_bytes'],
                    answer.metadata['exact_sum']['direct_sum_tensor_bytes'])
                stats['max_output_rank'] = max(stats['max_output_rank'],
                    answer.metadata.get('output_max_bond', 0))
                stats['support_blocks_removed'] = stats.get('support_blocks_removed', 0) + answer.metadata.get('support_blocks_removed', 0)
            elif method == 'native':
                # Native addition mutates private input layouts. The SVD lane
                # owns its private imports inside round_native_sum instead.
                ma = self._copy_mps(ma, self._new_tag('ADD-INPUT-A'))
                mb = self._copy_mps(mb, self._new_tag('ADD-INPUT-B'))
                with self._use_su2_frame():
                    self._driver_su2.addition(
                        bra, ma, mb,
                        mpo_a=float(ca), mpo_b=float(cb),
                        n_sweeps=self._mps_fit_sweeps,
                        tol=self._mps_fit_tol,
                        bra_bond_dims=[bd],
                        cutoff=getattr(self, "_mps_fit_cutoff", 0.0),
                        iprint=0,
                    )
            else:
                raise ValueError('Unknown MPS addition method: ' + method)
            return (self._scale_mps(bra, output_scale, out_tag)
                    if output_scale is not None else bra)

        if len(filtered) == 1:
            c, m = filtered[0]
            return self._scale_mps(m, c, tag)

        c0, m0 = filtered[0]
        c1, m1 = filtered[1]
        acc = add_two(c0, m0, c1, m1, tag)
        for i, (c, m) in enumerate(filtered[2:], start=2):
            acc = add_two(1.0, acc, c, m, self._new_tag(f"{tag}-SUM{i}"))
        return acc

    def _build_phase_aligned_state_mps(self):
        """Return state MPSes in the same global phase as ``self.ci_list``.

        This uses the small-CAS CSF round-trip only for validation.  In a
        production trajectory, any continuous MPS phase convention can be used
        as long as it is applied consistently.
        """
        phase_refs = (
            self._phase_ci_list
            if self._phase_ci_list is not None
            else self.ci_list
        )
        if (
            self.ncas != 2
            or tuple(self.nelec) != (1, 1)
            or any(ci is None for ci in phase_refs)
        ):
            return list(self._mps_states)

        out = []
        with self._use_su2_frame():
            for i, (mps, ci) in enumerate(zip(self._mps_states, phase_refs)):
                ref = fci_to_mps_via_csf(
                    self._driver_su2, ci, self.ncas, self.nelec,
                    tag=self._new_tag(f"PHASE-REF-{i}"),
                )
                phase = float(self._driver_su2.expectation(
                    ref, self._identity(), mps, iprint=0,
                ))
                sign = float(np.sign(phase) or 1.0)
                out.append(self._scale_mps(
                    mps, sign, tag=self._new_tag(f"STATE-{i}"),
                ))
        return out

    def _state_rdm12_mps(self, mps, tag: str):
        with self.timing.section("state_rdm12_mps", tag=tag):
            with self._use_su2_frame():
                safe = _prepare_trans_npdm_mps(
                    self._driver_su2, mps, tag=self._new_tag(tag),
                )
                dm1_b = self._driver_su2.get_1pdm(safe, iprint=0)
                dm2_b = self._driver_su2.get_2pdm(safe, iprint=0)
            out = _block2_trans_rdm12_to_pyscf(
                np.asarray(dm1_b), np.asarray(dm2_b)
            )
        return out

    def _geometry_fingerprint(self) -> str:
        """Hash of the orbital coefficients and nuclear geometry the caches
        are tied to.  Any change means the cached integrals/RDMs are stale."""
        import hashlib

        h = hashlib.sha1()
        h.update(np.ascontiguousarray(self.mo_coeff, dtype=np.float64).tobytes())
        try:
            h.update(np.ascontiguousarray(
                self.mol.atom_coords(), dtype=np.float64,
            ).tobytes())
        except Exception:
            pass
        return h.hexdigest()

    def invalidate_geometry_cache(self) -> None:
        """Drop every geometry-dependent cache so the response object can be
        reused at a new geometry.  Must be called whenever ``mo_coeff`` or the
        molecular geometry changes on a reused object (geometry scans,
        trajectory steps); otherwise the stale-cache guard in
        ``_build_eris_cache`` raises rather than returning wrong derivatives.
        """
        self._eris_cache = None
        self._mps_hcc_mpo = None
        self._hcc_shifted_mpo_cache = {}
        self._hci0_mps_cache = None
        self._corr_mps_cache = None
        self._eci0_mps_cache = None
        self._state_transition_rdm_cache = {}
        self._gmres_recycle_cache = None
        self._geom_fingerprint = None

    def prepare_geometry_cache(self):
        """Assemble the geometry-dependent, RHS-independent operator state once
        (integrals, state RDMs, per-state shifted Hamiltonians) so subsequent
        ``solve_mps`` / ``solve_nac_mps`` calls at this geometry reuse it.
        Returns ``self`` for chaining."""
        self._build_eris_cache()
        self._build_hcc_state_cache()
        for i in range(len(self._state_mps)):
            self._hcc_shifted_mpo(i)
        return self

    def _build_eris_cache(self):
        """Build response integral/RDM cache using state MPS RDMs.

        This mirrors the parent cache algebra but replaces the per-state
        ``direct_spin1.make_rdm12`` calls with block2 MPS RDM contractions.
        """
        fp = self._geometry_fingerprint()
        if getattr(self, "_eris_cache", None) is not None:
            if self._geom_fingerprint is not None and self._geom_fingerprint != fp:
                raise RuntimeError(
                    "CP-DMRG response cache is stale: mo_coeff/geometry "
                    "changed since the cache was built. Call "
                    "invalidate_geometry_cache() before reusing this response "
                    "object at a new geometry."
                )
            return self._eris_cache
        # Building fresh: stamp the geometry this cache is bound to.
        self._geom_fingerprint = fp

        ncore, ncas, nmo, nocc = (
            self.ncore, self.ncas, self.nmo, self.ncore + self.ncas
        )
        with self.timing.section("ao2mo", nmo=nmo, ncas=ncas):
            eris = self.mc.ao2mo(self.mo_coeff)

        casdm1_per = []
        casdm2_per = []
        for i, state in enumerate(self._state_mps):
            d1, d2 = self._state_rdm12_mps(state, tag=f"STATE-RDM-{i}")
            casdm1_per.append(d1)
            casdm2_per.append(d2)
        casdm1_per = np.asarray(casdm1_per)
        casdm2_per = np.asarray(casdm2_per)
        casdm1_avg = np.einsum("r,rpq->pq", self.weights, casdm1_per)
        casdm2_avg = np.einsum("r,rpqst->pqst", self.weights, casdm2_per)

        nroots = self.nstates
        paaa = np.empty((nmo, ncas, ncas, ncas))
        vhf_a_state = np.empty((nroots, nmo, nmo))
        g_dm2_state = np.empty((nroots, nmo, ncas))
        hdm2_state = np.empty((nroots, nmo, ncas, nmo, ncas))
        eri_cas = np.empty((ncas, ncas, ncas, ncas))
        dm2tmp = (
            casdm2_per.transpose(0, 2, 3, 1, 4)
            + casdm2_per.transpose(0, 1, 3, 2, 4)
        ).reshape(nroots, ncas**2, -1)
        jtmp = np.empty((nroots, nmo, ncas, ncas))
        ktmp = np.empty((nroots, nmo, ncas, ncas))
        for i in range(nmo):
            jbuf = eris.ppaa[i]
            kbuf = eris.papa[i]
            paaa[i] = jbuf[ncore:nocc]
            for r in range(nroots):
                vhf_a_state[r, i] = (
                    np.einsum("quv,uv->q", jbuf, casdm1_per[r])
                    - np.einsum("uqv,uv->q", kbuf, casdm1_per[r]) * 0.5
                )
                jtmp[r] = (
                    jbuf.reshape(nmo, -1)
                    @ casdm2_per[r].reshape(ncas * ncas, -1)
                ).reshape(nmo, ncas, ncas)
                ktmp[r] = (
                    kbuf.transpose(1, 0, 2).reshape(nmo, -1)
                    @ dm2tmp[r]
                ).reshape(nmo, ncas, ncas)
            if ncore <= i < nocc:
                eri_cas[i - ncore] = jbuf[ncore:nocc]
            hdm2_state[:, i] = (ktmp + jtmp).transpose(0, 2, 1, 3)

        for r in range(nroots):
            g_dm2_state[r] = np.einsum(
                "puwx,wxuv->pv", paaa, casdm2_per[r],
            )

        vhf_ca = eris.vhf_c[None] + vhf_a_state
        h1e_mo = self.mo_coeff.T @ self.mc.get_hcore() @ self.mo_coeff

        gpq = np.zeros((nroots, nmo, nmo))
        gpq[:, :, :ncore] = (
            h1e_mo[None, :, :ncore] + vhf_ca[:, :, :ncore]
        ) * 2
        gpq[:, :, ncore:nocc] = np.einsum(
            "pa,rab->rpb",
            h1e_mo[:, ncore:nocc] + eris.vhf_c[:, ncore:nocc],
            casdm1_per,
        )
        gpq[:, :, ncore:nocc] += g_dm2_state

        vhf_ca_avg = np.einsum("r,rpq->pq", self.weights, vhf_ca)
        hdm2_avg = np.einsum("r,rpqst->pqst", self.weights, hdm2_state)
        eri_cas = np.ascontiguousarray(eri_cas)
        h1cas_0 = (
            h1e_mo[ncore:nocc, ncore:nocc]
            + eris.vhf_c[ncore:nocc, ncore:nocc]
        )

        self._eris_cache = dict(
            eris=eris,
            h1e_mo=h1e_mo,
            paaa=paaa,
            eri_cas=eri_cas,
            vhf_a_state=vhf_a_state,
            vhf_ca_avg=vhf_ca_avg,
            casdm1_per=casdm1_per,
            casdm2_per=casdm2_per,
            casdm1_avg=casdm1_avg,
            casdm2_avg=casdm2_avg,
            gpq=gpq,
            hdm2_avg=hdm2_avg,
            h1cas_0=h1cas_0,
            hci0=None,
            eci0=None,
        )
        return self._eris_cache

    def _gpq_from_active_rdms(self, casdm1, casdm2, *, vhf_c=None):
        """Orbital-gradient matrix ``g_pq`` for one active-space density.

        This mirrors the ``gpq`` construction in
        ``pyscf.mcscf.newton_casscf.gen_g_hop`` but accepts the active-space
        1/2-RDMs directly.  It is used to build response RHS vectors without
        calling PySCF's dense-CI ``gen_g_hop`` path.
        """
        cache = self._build_eris_cache()
        eris = cache["eris"]
        h1e_mo = cache["h1e_mo"]
        paaa = cache["paaa"]
        if vhf_c is None:
            vhf_c = eris.vhf_c

        casdm1 = np.asarray(casdm1)
        casdm2 = np.asarray(casdm2)
        ncore, ncas, nmo, nocc = (
            self.ncore, self.ncas, self.nmo, self.ncore + self.ncas
        )
        vhf_a = np.empty((nmo, nmo))
        for i in range(nmo):
            jbuf = eris.ppaa[i]
            kbuf = eris.papa[i]
            vhf_a[i] = (
                np.einsum("quv,uv->q", jbuf, casdm1)
                - np.einsum("uqv,uv->q", kbuf, casdm1) * 0.5
            )

        gpq = np.zeros((nmo, nmo))
        vhf_ca = np.asarray(vhf_c) + vhf_a
        gpq[:, :ncore] = (
            h1e_mo[:, :ncore] + vhf_ca[:, :ncore]
        ) * 2
        gpq[:, ncore:nocc] = (
            h1e_mo[:, ncore:nocc] + np.asarray(vhf_c)[:, ncore:nocc]
        ) @ casdm1
        gpq[:, ncore:nocc] += np.einsum("puwx,wxuv->pv", paaa, casdm2)
        return gpq

    # ------------------------------------------------------------------
    # Conversion helpers for validation and tests
    # ------------------------------------------------------------------

    def ci_mps_from_fci_list(self, ci_list, label: str):
        """Build MPS CI blocks from FCI arrays for validation inputs/RHS."""
        if self.ncas != 2 or tuple(self.nelec) != (1, 1):
            raise NotImplementedError(
                "FCI to SU2 MPS validation conversion is implemented only for "
                "CAS(2,2) singlet."
            )
        out = []
        with self._use_su2_frame():
            for i, ci in enumerate(ci_list):
                ci = np.asarray(ci)
                if np.any(np.abs(ci) > 1.0e-14):
                    out.append(fci_to_mps_via_csf(
                        self._driver_su2, ci, self.ncas, self.nelec,
                        tag=self._new_tag(f"{label}-CI{i}"),
                    ))
                else:
                    out.append(self._zero_like(
                        self._state_mps[i], tag=self._new_tag(f"{label}-ZERO{i}"),
                    ))
        return out

    def vector_from_fci(
        self,
        kappa: np.ndarray,
        ci_list,
        label: str = "FROMFCI",
    ) -> MPSKrylovVector:
        return MPSKrylovVector(
            owner=self,
            kappa=self._canonical_kappa(kappa),
            ci_mps=self.ci_mps_from_fci_list(ci_list, label=label),
            label=label,
        )

    def vector_to_fci_list(self, vec: MPSKrylovVector):
        if self.ncas != 2 or tuple(self.nelec) != (1, 1):
            raise NotImplementedError(
                "MPS to FCI validation conversion is implemented only for "
                "CAS(2,2) singlet."
            )
        out = []
        with self._use_su2_frame():
            for mps in vec.ci_mps:
                out.append(site_tensor_to_fci(
                    self._driver_su2, mps, self.ncas, self.nelec,
                ))
        return out

    def flatten_for_validation(self, vec: MPSKrylovVector) -> np.ndarray:
        return self._flatten(vec.kappa, self.vector_to_fci_list(vec))

    # ------------------------------------------------------------------
    # MPS vector-space operations
    # ------------------------------------------------------------------

    def vector_inner(self, a: MPSKrylovVector, b: MPSKrylovVector) -> float:
        orb = float(np.dot(
            self.mc.pack_uniq_var(a.kappa),
            self.mc.pack_uniq_var(b.kappa),
        ))
        ci = 0.0
        for istate, (ma, mb) in enumerate(zip(a.ci_mps, b.ci_mps)):
            if (
                self._is_cached_zero_mps(istate, ma)
                or self._is_cached_zero_mps(istate, mb)
            ):
                continue
            ci += self._mps_overlap(ma, mb)
        return float(orb + ci)

    def vector_linear_combination(self, terms, label: str) -> MPSKrylovVector:
        """Return ``sum_i coeff_i * vector_i`` in mixed orbital/MPS form."""
        if not terms:
            raise ValueError("empty vector linear combination")
        if any(not np.isfinite(float(coeff)) for coeff, _vec in terms):
            raise ValueError("Vector coefficients must be finite")
        kappa = np.zeros_like(terms[0][1].kappa)
        for coeff, vec in terms:
            kappa += float(coeff) * vec.kappa
        kappa = self._canonical_kappa(kappa)

        ci_out = []
        for istate in range(self.nstates):
            # A tiny coefficient may multiply a large MPS. Relative pruning,
            # when needed, belongs in _combine_mps after measuring both norms.
            ci_terms = [
                (float(coeff), vec.ci_mps[istate])
                for coeff, vec in terms
                if (
                    float(coeff) != 0.0
                    and not self._is_cached_zero_mps(istate, vec.ci_mps[istate])
                )
            ]
            if not ci_terms:
                ci_out.append(self._zero_state_mps(istate))
                continue
            ci_out.append(self._combine_mps(
                ci_terms, tag=self._new_tag(f"{label}-CI{istate}"),
            ))
        return MPSKrylovVector(self, kappa, ci_out, label=label)

    # ------------------------------------------------------------------
    # MPS Hessian blocks
    # ------------------------------------------------------------------

    def _hcc_mpo(self):
        if self._mps_hcc_mpo is None:
            cache = self._build_eris_cache()
            with self._use_su2_frame():
                self._mps_hcc_mpo = self._driver_su2.get_qc_mpo(
                    np.asarray(cache["h1cas_0"]),
                    np.asarray(cache["eri_cas"]),
                    ecore=0.0,
                    iprint=0,
                )
        return self._mps_hcc_mpo

    def _hcc_shifted_mpo(self, state: int):
        state = int(state)
        if state not in self._hcc_shifted_mpo_cache:
            cache = self._build_eris_cache()
            self._build_hcc_state_cache()
            with self._use_su2_frame():
                self._hcc_shifted_mpo_cache[state] = self._driver_su2.get_qc_mpo(
                    np.asarray(cache["h1cas_0"]),
                    np.asarray(cache["eri_cas"]),
                    ecore=-float(self._eci0_mps_cache[state]),
                    iprint=0,
                )
        return self._hcc_shifted_mpo_cache[state]

    def _sigma_mps(self, mpo, mps, tag: str):
        fit_options = {}
        if getattr(self, "_mps_fit_rank_policy", "input") == "response":
            fit_options["bra_bond_dim"] = self._m_compress
        with self._use_su2_frame():
            sig, _ = single_site_sigma_mps_native(
                self._driver_su2, mpo, mps,
                out_tag=tag,
                n_sweeps=self._mps_fit_sweeps,
                tol=self._mps_fit_tol,
                M_compress=self._m_compress,
                cutoff=getattr(self, "_mps_fit_cutoff", 0.0),
                iprint=0,
                **fit_options,
            )
        return sig

    def _build_hcc_state_cache(self):
        if self._hci0_mps_cache is not None:
            return
        mpo = self._hcc_mpo()
        hci0 = []
        corr = []
        eci0 = []
        for i, state in enumerate(self._state_mps):
            # In shifted mode E is an independent expectation and the
            # correction is built from (H-E)|Psi>. The unshifted H|Psi>
            # cache has no numerical consumers in this implementation.
            # Keep the original route by default and in difference mode.
            skip_unshifted = (getattr(self, '_skip_unused_reference_sigma', False)
                              and getattr(self, '_reference_residual_mode', 'difference') == 'shifted')
            sig = (None if skip_unshifted else
                   self._sigma_mps(mpo, state, tag=self._new_tag(f"HCI0-{i}")))
            if getattr(self, "_reference_residual_mode", "difference") == "shifted":
                # Measure E without a fitted H|Psi> intermediate and contract
                # (H-E)|Psi> directly. This avoids subtracting two large fitted
                # vectors to recover a much smaller reference CI residual.
                norm = self._mps_overlap(state, state)
                if not np.isfinite(norm) or norm <= 0:
                    raise ValueError("Reference MPS has invalid norm")
                with self._use_su2_frame():
                    e = float(self._driver_su2.expectation(state, mpo, state, iprint=0)) / norm
                    if not np.isfinite(e):
                        raise ValueError("Nonfinite reference expectation energy")
                    cache = self._build_eris_cache()
                    shifted = self._driver_su2.get_qc_mpo(
                        np.asarray(cache["h1cas_0"]), np.asarray(cache["eri_cas"]),
                        ecore=-e, iprint=0,
                    )
                self._hcc_shifted_mpo_cache[i] = shifted
                if getattr(self, '_reference_residual_fit', 'legacy') == 'svd_refine':
                    from reference_residual_fit import two_site_reference, refine_sigma
                    private = two_site_reference(self, state)
                    initial = self._sigma_mps(shifted, private, tag=self._new_tag(f"CORR-SHIFT-SEED-{i}"))
                    c, report = refine_sigma(self, shifted, private, initial, root=i)
                    self.reference_residual_refinement.append(report)
                else:
                    c = self._sigma_mps(shifted, state, tag=self._new_tag(f"CORR-SHIFT-{i}"))
            else:
                e = self._mps_overlap(state, sig)
                c = self._combine_mps(
                    [(1.0, sig), (-e, state)],
                    tag=self._new_tag(f"CORR-{i}"),
                )
            hci0.append(sig)
            corr.append(c)
            eci0.append(float(e))
        self._hci0_mps_cache = hci0
        self._corr_mps_cache = corr
        self._eci0_mps_cache = eci0

    def H_CC_apply_mps(self, ci_mps_list) -> list:
        self._build_hcc_state_cache()
        out = []
        for i, (trial, state, corr, e, w) in enumerate(zip(
            ci_mps_list,
            self._state_mps,
            self._corr_mps_cache,
            self._eci0_mps_cache,
            self.weights,
        )):
            if self._is_cached_zero_mps(i, trial):
                out.append(self._zero_state_mps(i))
                continue
            # Use (H - E_i) as the MPO so the output combination has one fewer
            # fitted MPS term in every Krylov matvec.
            sig = self._sigma_mps(
                self._hcc_shifted_mpo(i), trial,
                tag=self._new_tag(f"HCC-SIG-{i}"),
            )
            ovlp = self._mps_overlap(state, trial)
            corr_dot = self._mps_overlap(state, sig)
            scale = 2.0 * float(w)
            out_i = self._combine_mps(
                [
                    (scale, sig),
                    (-scale * ovlp, corr),
                    (-scale * corr_dot, state),
                ],
                tag=self._new_tag(f"HCC-OUT-{i}"),
            )
            out.append(out_i)
        return out

    def H_CO_apply_mps(self, kappa: np.ndarray) -> list:
        if not np.any(np.abs(kappa) > 1.0e-14):
            return self.zero_ci_mps_list(label="HCO-ZERO")
        cache = self._build_eris_cache()
        eris = cache["eris"]
        h1e_mo = cache["h1e_mo"]
        paaa = cache["paaa"]
        ncore, ncas, nmo, nocc = (
            self.ncore, self.ncas, self.nmo, self.ncore + self.ncas
        )
        rc = kappa[:, :ncore]
        ra = kappa[:, ncore:nocc]

        ddm_c = np.zeros((nmo, nmo))
        ddm_c[:, :ncore] = rc[:, :ncore] * 2
        ddm_c[:ncore, :] += rc[:, :ncore].T * 2

        jk = np.zeros((ncas, ncas))
        for i in range(nmo):
            jbuf = eris.ppaa[i]
            kbuf = eris.papa[i]
            jk += np.einsum("quv,q->uv", jbuf, ddm_c[i])
            jk -= np.einsum("uqv,q->uv", kbuf, ddm_c[i]) * 0.5

        aaaa = np.dot(ra.T, paaa.reshape(nmo, -1)).reshape([ncas] * 4)
        aaaa = aaaa + aaaa.transpose(1, 0, 2, 3)
        aaaa = aaaa + aaaa.transpose(2, 3, 0, 1)

        h1aa = np.dot(h1e_mo[ncore:nocc] + eris.vhf_c[ncore:nocc], ra)
        h1aa = h1aa + h1aa.T + jk

        with self._use_su2_frame():
            mpo = self._driver_su2.get_qc_mpo(
                np.asarray(h1aa), np.asarray(aaaa), ecore=0.0, iprint=0,
            )

        out = []
        for i, (state, w) in enumerate(zip(self._state_mps, self.weights)):
            sig = self._sigma_mps(mpo, state, tag=self._new_tag(f"HCO-SIG-{i}"))
            proj = self._mps_overlap(state, sig)
            scale = 2.0 * float(w)
            projected = self._combine_mps(
                [(scale, sig), (-scale * proj, state)],
                tag=self._new_tag(f"HCO-PROJ-{i}"),
            )
            out.append(projected)
        return out

    def H_OC_apply_mps(self, ci_mps_list) -> np.ndarray:
        if all(
            self._is_cached_zero_mps(i, trial)
            for i, trial in enumerate(ci_mps_list)
        ):
            return np.zeros((self.nmo, self.nmo))

        cache = self._build_eris_cache()
        eris = cache["eris"]
        h1e_mo = cache["h1e_mo"]
        paaa = cache["paaa"]
        gpq = cache["gpq"]

        ncore, ncas, nmo, nocc = (
            self.ncore, self.ncas, self.nmo, self.ncore + self.ncas
        )
        tdm1 = np.zeros((ncas, ncas))
        tdm2 = np.zeros((ncas, ncas, ncas, ncas))
        s10 = np.zeros(self.nstates)
        for i, (trial, state, w) in enumerate(zip(
            ci_mps_list, self._state_mps, self.weights,
        )):
            if self._is_cached_zero_mps(i, trial):
                continue
            with self._use_su2_frame():
                d1, d2 = transition_rdm_site_replacement_mps(
                    self._driver_su2, trial, state, ncas, self.nelec,
                    trial_tag=self._new_tag(f"HOC-{i}"),
                )
            tdm1 += float(w) * d1
            tdm2 += float(w) * d2
            s10[i] = self._mps_overlap(trial, state) * 2.0 * float(w)

        tdm1 = tdm1 + tdm1.T
        tdm2 = tdm2 + tdm2.transpose(1, 0, 3, 2)
        tdm2 = (tdm2 + tdm2.transpose(2, 3, 0, 1)) * 0.5

        vhf_a = np.empty((nmo, ncore))
        for i in range(nmo):
            jbuf = eris.ppaa[i]
            kbuf = eris.papa[i]
            vhf_a[i] = np.einsum("quv,uv->q", jbuf[:ncore], tdm1)
            vhf_a[i] -= np.einsum("uqv,uv->q", kbuf[:, :ncore], tdm1) * 0.5

        g_dm2 = np.einsum("puwx,wxuv->pv", paaa, tdm2)
        x2 = np.zeros((nmo, nmo))
        x2[:, :ncore] += (
            (h1e_mo[:, :ncore] + eris.vhf_c[:, :ncore]) * s10.sum()
            + vhf_a
        ) * 2
        x2[:, ncore:nocc] += (
            h1e_mo[:, ncore:nocc] + eris.vhf_c[:, ncore:nocc]
        ) @ tdm1
        x2[:, ncore:nocc] += g_dm2
        x2 -= np.einsum("r,rpq->pq", s10, gpq)
        return (x2 - x2.T) * 2.0

    def H_OO_apply(self, kappa: np.ndarray) -> np.ndarray:
        """Orbital-orbital Hessian block from MPS-derived SA RDMs.

        This replaces the parent implementation that calls PySCF
        ``newton_casscf.gen_g_hop`` with dense CI vectors.  The algebra follows
        the H_oo block in PySCF's Newton CASSCF code, using cached state RDMs
        obtained from block2 MPS contractions.
        """
        kappa = self._canonical_kappa(kappa)
        kappa_packed = self.mc.pack_uniq_var(kappa)
        if kappa_packed.size == 0:
            return np.zeros_like(kappa)

        cache = self._build_eris_cache()
        eris = cache["eris"]
        h1e_mo = cache["h1e_mo"]
        casdm1 = cache["casdm1_avg"]
        gpq = cache["gpq"]
        vhf_ca = cache["vhf_ca_avg"]
        hdm2 = cache["hdm2_avg"]
        ncore, ncas, nmo, nocc = (
            self.ncore, self.ncas, self.nmo, self.ncore + self.ncas
        )

        dm1 = np.zeros((nmo, nmo))
        idx = np.arange(ncore)
        dm1[idx, idx] = 2.0
        dm1[ncore:nocc, ncore:nocc] = casdm1

        x1 = kappa
        x2 = h1e_mo @ x1 @ dm1
        g_orb = np.einsum("r,rpq->pq", self.weights, gpq)
        x2 -= (g_orb + g_orb.T) @ x1 * 0.5
        x2[:ncore] += x1[:ncore, ncore:] @ vhf_ca[ncore:] * 2.0
        x2[ncore:nocc] += casdm1 @ x1[ncore:nocc] @ eris.vhf_c
        x2[:, ncore:nocc] += np.einsum(
            "purv,rv->pu", hdm2, x1[:, ncore:nocc],
        )

        if ncore > 0:
            va, vc = self.mc.update_jk_in_ah(
                self.mo_coeff, x1, casdm1, eris,
            )
            x2[ncore:nocc] += va
            x2[:ncore, ncore:] += vc

        return self._canonical_kappa((x2 - x2.T) * 2.0)

    def weighted_lci_transition_rdm_mps(self, ci_mps_list):
        """Weighted SA transition RDM ``sum_I w_I <L_I|E|I>`` from MPS Lci."""
        tdm1 = np.zeros((self.ncas, self.ncas))
        tdm2 = np.zeros((self.ncas, self.ncas, self.ncas, self.ncas))
        with self.timing.section(
            "weighted_lci_transition_rdm", n_states=len(ci_mps_list),
        ):
            for i, (trial, state, w) in enumerate(zip(
                ci_mps_list, self._state_mps, self.weights,
            )):
                if self._is_cached_zero_mps(i, trial):
                    continue
                with self._use_su2_frame():
                    d1, d2 = transition_rdm_site_replacement_mps(
                        self._driver_su2, trial, state, self.ncas, self.nelec,
                        trial_tag=self._new_tag(f"LCI-TDM-{i}"),
                    )
                tdm1 += float(w) * d1
                tdm2 += float(w) * d2
        return tdm1, tdm2

    def Lci_dot_dgci_dx_mps(
        self,
        lci_mps_list,
        *,
        mo_coeff=None,
        atmlst=None,
        mf_grad=None,
        eris=None,
        verbose=None,
    ):
        """Assemble the CI-Lagrange nuclear derivative from MPS Lci vectors."""
        tdm1, tdm2 = self.weighted_lci_transition_rdm_mps(lci_mps_list)
        return Lci_dot_dgci_dx_from_tdm(
            tdm1, tdm2, self.mc,
            mo_coeff=self.mo_coeff if mo_coeff is None else mo_coeff,
            atmlst=atmlst,
            mf_grad=mf_grad,
            eris=eris,
            verbose=verbose,
            symmetrize=True,
        )

    def LdotJnuc_mps(
        self,
        kappa: np.ndarray,
        lci_mps_list,
        *,
        mo_coeff=None,
        ci=None,
        atmlst=None,
        mf_grad=None,
        eris=None,
        verbose=None,
    ):
        """Full Lagrange nuclear derivative from dense orbital and MPS CI parts."""
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        if ci is None:
            ci = self.ci_list
        with self.timing.section("LdotJnuc_mps"):
            with self.timing.section("Lci_dot_dgci_dx_mps"):
                de_lci = self.Lci_dot_dgci_dx_mps(
                    lci_mps_list,
                    mo_coeff=mo_coeff,
                    atmlst=atmlst,
                    mf_grad=mf_grad,
                    eris=eris,
                    verbose=verbose,
                )
            cache = self._build_eris_cache()
            with self.timing.section("Lorb_dot_dgorb_dx"):
                de_lorb = Lorb_dot_dgorb_dx_from_rdms(
                    np.asarray(kappa),
                    cache["casdm1_avg"],
                    cache["casdm2_avg"],
                    self.mc,
                    mo_coeff=mo_coeff,
                    atmlst=atmlst,
                    mf_grad=mf_grad,
                    eris=eris,
                    verbose=verbose,
                )
        return de_lci + de_lorb

    def matvec_mps(self, vec: MPSKrylovVector) -> MPSKrylovVector:
        kappa_in = self._canonical_kappa(vec.kappa)
        t0 = time.perf_counter()
        kappa_hoc = self.H_OC_apply_mps(vec.ci_mps)
        self._add_timing("H_OC_apply_mps", time.perf_counter() - t0)
        t0 = time.perf_counter()
        ci_hco = self.H_CO_apply_mps(kappa_in)
        self._add_timing("H_CO_apply_mps", time.perf_counter() - t0)
        t0 = time.perf_counter()
        ci_hcc = self.H_CC_apply_mps(vec.ci_mps)
        self._add_timing("H_CC_apply_mps", time.perf_counter() - t0)
        t0 = time.perf_counter()
        kappa_hoo = (
            self.H_OO_apply(kappa_in)
            if kappa_in.size else np.zeros_like(kappa_in)
        )
        self._add_timing("H_OO_apply", time.perf_counter() - t0)
        kappa_out = self._canonical_kappa(kappa_hoo + kappa_hoc)

        ci_out = []
        t0 = time.perf_counter()
        for i, (a, b) in enumerate(zip(ci_hco, ci_hcc)):
            merged = self._combine_mps(
                [(1.0, a), (1.0, b)],
                tag=self._new_tag(f"MV-CI{i}"),
            )
            for j, state in enumerate(self._state_mps):
                ovlp = self._mps_overlap(merged, state)
                if ovlp != 0.0:
                    merged = self._combine_mps(
                        [(1.0, merged), (-ovlp, state)],
                        tag=self._new_tag(f"MV-PROJ{i}-{j}"),
                    )
            ci_out.append(merged)
        self._add_timing("matvec_ci_merge_project", time.perf_counter() - t0)

        return MPSKrylovVector(self, kappa_out, ci_out, label="A" + vec.label)

    # ------------------------------------------------------------------
    # Pure-MPS Arnoldi/GMRES
    # ------------------------------------------------------------------

    def zero_vector_mps(self, label: str = "ZERO") -> MPSKrylovVector:
        return MPSKrylovVector(
            self,
            np.zeros((self.nmo, self.nmo)),
            self.zero_ci_mps_list(label=label),
            label=label,
        )

    def _zero_state_mps(self, state: int):
        state = int(state)
        if state not in self._zero_state_mps_cache:
            self._zero_state_mps_cache[state] = self._zero_like(
                self._state_mps[state],
                tag=self._new_tag(f"ZERO-STATE-{state}"),
            )
        return self._zero_state_mps_cache[state]

    def zero_ci_mps_list(self, label: str = "ZERO-CI") -> list:
        return [self._zero_state_mps(i) for i in range(self.nstates)]

    def project_ci_mps_list(
        self,
        ci_mps_list,
        label: str = "PROJ-CI",
        *,
        mode: str = "slot",
    ):
        """Project CI-MPS slots out of the SA reference-root subspace.

        PySCF's dense response solver projects each CI Lagrange multiplier
        against its corresponding reference root after solving.  MPS linear
        combinations/compressions can reintroduce small root components, so
        the production MPS path enforces the same final gauge immediately
        before the Lagrange nuclear derivative is assembled.
        """
        mode = str(mode).strip().lower()
        if mode not in {"slot", "all"}:
            raise ValueError(f"unknown CI-MPS projection mode {mode!r}")
        projected = []
        max_before = 0.0
        max_after = 0.0
        for i, mps in enumerate(ci_mps_list):
            if self._is_cached_zero_mps(i, mps):
                projected.append(self._zero_state_mps(i))
                continue
            terms = [(1.0, mps)]
            refs = (
                [(i, self._state_mps[i])]
                if mode == "slot"
                else list(enumerate(self._state_mps))
            )
            for j, state in refs:
                ovlp = self._mps_overlap(state, mps)
                max_before = max(max_before, abs(float(ovlp)))
                if ovlp != 0.0:
                    terms.append((-float(ovlp), state))
            if len(terms) == 1:
                out = self._copy_mps(mps, tag=self._new_tag(f"{label}-{i}"))
            else:
                out = self._combine_mps(
                    terms, tag=self._new_tag(f"{label}-{i}"),
                )
            for _, state in refs:
                max_after = max(max_after, abs(float(self._mps_overlap(state, out))))
            projected.append(out)
        return projected, {
            "max_root_overlap_before_projection": float(max_before),
            "max_root_overlap_after_projection": float(max_after),
        }

    def project_vector_ci_mps(
        self,
        vec: MPSKrylovVector,
        label: str,
        *,
        mode: str = "all",
    ):
        ci_mps, meta = self.project_ci_mps_list(
            vec.ci_mps, label=label, mode=mode,
        )
        return MPSKrylovVector(self, vec.kappa, ci_mps, label=vec.label), meta

    def _hcc_inverse_initial_guess(self, rhs: MPSKrylovVector):
        """Approximate CI initial guess from block2 inverse-MPO fitting.

        This is a correction-vector style preconditioner for the active-space
        CI slots only.  The subsequent MPS-GMRES still solves the full coupled
        response equation and corrects this initial guess, so this optional
        path should only affect convergence speed.

        Near-degeneracy hardening: the multiply penalty covers ALL reference
        roots (a penalty of weight ``initial_guess_proj_weight`` is only a
        soft level shift whose leakage scales like coupling/weight), and the
        result is projected EXACTLY against all roots afterwards, so a
        near-degenerate (E_j - E_i) direction can never dominate the guess.
        The guess is also scaled by 1/(2*w_i): the coupled CI block is
        2*w_i*P(H-E_i)P, while the multiply inverts the bare shift.
        """
        ci_guess = []
        t0 = time.perf_counter()
        for i, rhs_i in enumerate(rhs.ci_mps):
            if self._is_cached_zero_mps(i, rhs_i):
                ci_guess.append(self._zero_state_mps(i))
                continue
            bra = self._copy_mps(
                rhs_i,
                tag=self._new_tag(f"X0-HCC-BRA-{i}"),
            )
            private_rhs = self._copy_mps(rhs_i, self._new_tag(f"X0-HCC-RHS-{i}"))
            private_roots = [self._copy_mps(root, self._new_tag(f"X0-HCC-ROOT-{i}-{j}"))
                             for j, root in enumerate(self._state_mps)]
            with self._use_su2_frame():
                private_roots = [self._driver_su2.adjust_mps(root, dot=root.dot)[0]
                                 for root in private_roots]
                self._driver_su2.multiply(
                    bra,
                    self._identity(),
                    private_rhs,
                    left_mpo=self._hcc_shifted_mpo(i),
                    n_sweeps=max(self._initial_guess_sweeps, 1),
                    tol=self._initial_guess_tol,
                    bra_bond_dims=[self._m_compress],
                    proj_mpss=private_roots,
                    proj_weights=[self._initial_guess_proj_weight]
                    * len(self._state_mps),
                    linear_max_iter=4000,
                    iprint=0,
                )
            for j, root in enumerate(self._state_mps):
                ovlp = self._mps_overlap(root, bra)
                if ovlp != 0.0:
                    bra = self._combine_mps(
                        [(1.0, bra), (-ovlp, root)],
                        tag=self._new_tag(f"X0-HCC-PROJ-{i}-{j}"),
                    )
            w_i = float(np.asarray(self.weights).ravel()[i])
            if w_i > 0.0 and abs(2.0 * w_i - 1.0) > 1.0e-14:
                bra = self._scale_mps(
                    bra, 1.0 / (2.0 * w_i),
                    tag=self._new_tag(f"X0-HCC-WSC-{i}"),
                )
            ci_guess.append(bra)
        self._add_timing("initial_guess_hcc_inverse", time.perf_counter() - t0)
        return MPSKrylovVector(
            self,
            np.zeros_like(rhs.kappa),
            ci_guess,
            label="X0-HCC",
        )

    def _gmres_recycle_initial_guess(self, rhs: MPSKrylovVector):
        """Build an initial guess from the previous GMRES Arnoldi subspace.

        The SA-CASSCF response operator is identical for the gradient and NAC
        RHSs at a fixed geometry.  After solving one RHS, the Arnoldi relation
        ``A Q_n = Q_{n+1} H`` gives a cheap least-squares approximation for a
        subsequent RHS without extra MPS matvecs:

            min_y || P_Q b - Q_{n+1} H y ||,  x0 = Q_n y.

        This is a recycled-subspace initial guess only; the following GMRES
        solve still forms the explicit residual and converges to the requested
        tolerance.
        """
        cache = self._gmres_recycle_cache
        if not cache:
            return None
        q = list(cache.get("q", ()))
        h = np.asarray(cache.get("h", np.zeros((0, 0))), dtype=float)
        if h.ndim != 2 or h.shape[1] == 0 or len(q) < h.shape[0]:
            return None
        t0 = time.perf_counter()
        coeff_rhs = np.array([q[i].inner(rhs) for i in range(h.shape[0])])
        y, *_ = np.linalg.lstsq(h, coeff_rhs, rcond=None)
        terms = [
            (float(c), q[i])
            for i, c in enumerate(y[:h.shape[1]])
            if float(c) != 0.0
        ]
        self._add_timing("initial_guess_gmres_recycle_project",
                         time.perf_counter() - t0)
        if not terms:
            return None
        t0 = time.perf_counter()
        x0 = self.vector_linear_combination(terms, label="X0-RECYCLE")
        self._add_timing("initial_guess_gmres_recycle_build",
                         time.perf_counter() - t0)
        return x0

    def initial_guess_vector_mps(self, rhs: MPSKrylovVector):
        if self._initial_guess in {"zero", "none", ""}:
            return None
        if self._initial_guess in {
            "gmres-recycle", "gmres_recycle", "recycle", "recycled-gmres",
        }:
            return self._gmres_recycle_initial_guess(rhs)
        if self._initial_guess in {
            "hcc-inverse", "hcc_inverse", "ci-hcc-inverse",
        }:
            return self._hcc_inverse_initial_guess(rhs)
        raise ValueError(f"Unknown MPS response initial_guess={self._initial_guess!r}")

    def build_rhs_mps(self, state: int) -> MPSKrylovVector:
        """Build a state-gradient response RHS without dense CI vectors.

        PySCF's dense-CI RHS is the state-specific orbital gradient plus the
        CI residual for the target state.  The orbital part is computed from
        the target state's MPS RDMs; the CI part is the active-space residual
        ``(H-E)|Psi_state>`` represented directly as an MPS.  For a fully
        converged DMRG eigenstate this CI residual should be numerically small,
        but retaining it preserves the PySCF response convention.
        """
        state = int(state)
        cache = self._build_eris_cache()
        gpq_state = cache["gpq"][state]
        rhs_kappa = -self._canonical_kappa((gpq_state - gpq_state.T) * 2.0)

        self._build_hcc_state_cache()
        rhs_ci = self.zero_ci_mps_list(label=f"RHS-G{state}")
        rhs_ci[state] = self._scale_mps(
            self._corr_mps_cache[state],
            -2.0,
            tag=self._new_tag(f"RHS-G{state}-CI"),
        )
        return MPSKrylovVector(self, rhs_kappa, rhs_ci, label=f"RHS-G{state}")

    def _state_transition_rdm_mps(self, bra: int, ket: int):
        key = (int(bra), int(ket))
        if key in self._state_transition_rdm_cache:
            d1, d2 = self._state_transition_rdm_cache[key]
            return d1.copy(), d2.copy()
        with self._use_su2_frame():
            d1, d2 = transition_rdm_site_replacement_mps(
                self._driver_su2,
                self._state_mps[int(bra)],
                self._state_mps[int(ket)],
                self.ncas,
                self.nelec,
                trial_tag=self._new_tag(f"STATE-TDM-{bra}-{ket}"),
            )
        self._state_transition_rdm_cache[key] = (np.asarray(d1), np.asarray(d2))
        return d1.copy(), d2.copy()

    def build_rhs_nac_mps(self, state_pair: tuple[int, int]) -> MPSKrylovVector:
        """Build a NAC response RHS without dense CI vectors.

        The convention follows ``pyscf.nac.sacasscf``: ``state_pair`` is
        ``(ket, bra)``.  The orbital RHS is built from the symmetrized
        transition density ``<bra|E|ket>`` with the active-space core
        correction used by PySCF's NAC implementation.  The CI slots are MPS
        residuals crossed between the two roots, matching PySCF's dense-CI
        assignment.
        """
        ket, bra = int(state_pair[0]), int(state_pair[1])
        d1, d2 = self._state_transition_rdm_mps(bra, ket)
        castm1 = 0.5 * (d1 + d1.T)
        castm2 = 0.5 * (d2 + d2.transpose(1, 0, 3, 2))

        cache = self._build_eris_cache()
        eris = cache["eris"]
        moH = self.mo_coeff.conj().T
        vnocore = np.asarray(eris.vhf_c).copy()
        vnocore[:, :self.ncore] = (
            -moH @ self.mc.get_hcore() @ self.mo_coeff[:, :self.ncore]
        )
        gpq = self._gpq_from_active_rdms(castm1, castm2, vhf_c=vnocore)
        rhs_kappa = -self._canonical_kappa((gpq - gpq.T) * 2.0)

        self._build_hcc_state_cache()
        rhs_ci = self.zero_ci_mps_list(label=f"RHS-NAC{ket}-{bra}")

        # PySCF assigns 0.5*g_all_ket to the bra slot and 0.5*g_all_bra to
        # the ket slot.  Since g_all_ci = 2*(H-E)|Psi>, the assigned vector is
        # just the active-space residual MPS.
        corr_bra = self._copy_mps(
            self._corr_mps_cache[bra],
            tag=self._new_tag(f"RHS-NAC-CORR-BRA{bra}"),
        )
        ov_bra = self._mps_overlap(self._state_mps[bra], corr_bra)
        rhs_ci[ket] = self._combine_mps(
            [(1.0, corr_bra), (-ov_bra, self._state_mps[bra])],
            tag=self._new_tag(f"RHS-NAC-KET{ket}"),
        )

        corr_ket = self._copy_mps(
            self._corr_mps_cache[ket],
            tag=self._new_tag(f"RHS-NAC-CORR-KET{ket}"),
        )
        ov_ket = self._mps_overlap(self._state_mps[ket], corr_ket)
        rhs_ci[bra] = self._combine_mps(
            [(1.0, corr_ket), (-ov_ket, self._state_mps[ket])],
            tag=self._new_tag(f"RHS-NAC-BRA{bra}"),
        )

        rhs_ci = [
            self._scale_mps(v, -1.0, tag=self._new_tag(f"RHS-NAC-SIGN{i}"))
            for i, v in enumerate(rhs_ci)
        ]
        return MPSKrylovVector(self, rhs_kappa, rhs_ci, label=f"RHS-NAC{ket}-{bra}")

    def gmres_mps(
        self,
        rhs: MPSKrylovVector,
        *,
        tol: float = 1.0e-8,
        max_iter: int = 30,
        verbose: bool = False,
    ):
        """Solve ``A x = rhs`` with Arnoldi basis vectors stored as MPS."""
        self._reset_timing()
        # Keep the norm of the *physical* RHS before applying a recycled or
        # preconditioned initial guess.  Convergence is certified against this
        # original equation, not against the (often orders-of-magnitude
        # smaller) initial defect ``rhs - A*x0``.
        rhs_norm_reference = rhs.norm()
        if rhs_norm_reference < 1.0e-14:
            sol = self.zero_vector_mps("SOL-ZERO")
            return sol, 0, {
                "residual": 0.0,
                "relative_residual": 0.0,
                "niter": 0,
                "timings_s": {},
                "initial_guess": self._initial_guess,
            }
        x0 = self.initial_guess_vector_mps(rhs)
        if x0 is not None:
            t0 = time.perf_counter()
            ax0 = self.matvec_mps(x0)
            rhs = rhs.add_scaled(ax0, -1.0, label="RHS-X0")
            self._add_timing("initial_guess_residual_build", time.perf_counter() - t0)

        beta = rhs.norm()
        if beta < 1.0e-14:
            sol = self.zero_vector_mps("SOL-ZERO") if x0 is None else x0
            return sol, 0, {
                "residual": 0.0,
                "relative_residual": 0.0,
                "niter": 0,
                "timings_s": {},
                "initial_guess": self._initial_guess,
            }
        # ``tol`` is a relative-residual tolerance, matching
        # :func:`certified_response.certify_response`.  The previous
        # ``residual <= tol OR residual <= tol*||b||`` rule silently became an
        # absolute tolerance whenever ``||b|| < 1``.  Small but non-zero CP
        # right-hand sides could therefore be reported as converged with a
        # percent-level relative residual and were then (correctly) rejected
        # by the independent certificate.  Use one scale-consistent target in
        # the solver and the certificate.
        conv_target = relative_residual_target(rhs_norm_reference, tol)

        q = [rhs.scaled(1.0 / beta, label="Q0")]
        h = np.zeros((max_iter + 1, max_iter), dtype=float)
        y_best = None
        n_best = 0
        residual = beta
        true_converged = False
        solve_t0 = time.perf_counter()
        # stagnation tracking: a singular (near-degenerate) response plateaus the
        # residual; break early rather than accumulate untruncated Krylov vectors.
        stag_best = beta
        stag_since = 0
        stagnated = False
        deadline = (solve_t0 + float(self._wall_budget_s)
                    if self._wall_budget_s else None)

        for j in range(max_iter):
            if deadline is not None and time.perf_counter() > deadline:
                raise ResponseBudgetExceeded(
                    f"MPS-GMRES wall budget {self._wall_budget_s:.0f}s exceeded at "
                    f"iter {j} (residual {residual:.3e})",
                    residual=float(residual), niter=j,
                )
            t0 = time.perf_counter()
            w = self.matvec_mps(q[j])
            self._add_timing("gmres_matvec_total", time.perf_counter() - t0)
            t0 = time.perf_counter()
            for i in range(j + 1):
                h[i, j] = q[i].inner(w)
                w = w.add_scaled(q[i], -h[i, j], label=f"ORTH{j}-{i}")
            h[j + 1, j] = w.norm()
            self._add_timing("gmres_orthogonalization", time.perf_counter() - t0)
            if h[j + 1, j] > 1.0e-13 and j + 1 == len(q):
                t0 = time.perf_counter()
                q.append(w.scaled(1.0 / h[j + 1, j], label=f"Q{j + 1}"))
                self._add_timing("gmres_basis_normalization", time.perf_counter() - t0)

            t0 = time.perf_counter()
            e1 = np.zeros(j + 2)
            e1[0] = beta
            y, *_ = np.linalg.lstsq(h[:j + 2, :j + 1], e1, rcond=None)
            residual = float(np.linalg.norm(e1 - h[:j + 2, :j + 1] @ y))
            self._add_timing("gmres_small_lstsq", time.perf_counter() - t0)
            y_best = y
            n_best = j + 1
            self.timing.add("gmres_iter", 0.0, iter=j + 1, residual=residual)

            projected_converged = residual <= conv_target
            lucky_breakdown = h[j + 1, j] <= 1.0e-13
            true_residual = None
            if projected_converged or lucky_breakdown:
                # The projected (Arnoldi) residual ||e1 - H y|| is only equal to
                # the true residual ||rhs - A x|| when the basis is exactly
                # orthonormal and A Q = Q H holds exactly. Lossy MPS addition
                # (and any recycled guess or preconditioner that reshapes the
                # basis) breaks that, so the projected estimate can be
                # optimistic. Verify the explicit residual before stopping.
                cand = self.vector_linear_combination(
                    [(float(y[i]), q[i]) for i in range(j + 1)],
                    label=f"GMRES-CAND{j}",
                )
                t_res = time.perf_counter()
                true_residual = rhs.add_scaled(
                    self.matvec_mps(cand), -1.0, label=f"GMRES-TRUERES{j}",
                ).norm()
                self._add_timing(
                    "gmres_true_residual_check", time.perf_counter() - t_res,
                )
                self.timing.add(
                    "gmres_true_residual", 0.0, iter=j + 1,
                    projected=residual, true=true_residual,
                )

            if self._verbose_solver:
                extra = (f" true={true_residual:.3e}"
                         if true_residual is not None else "")
                print(
                    f"  MPS-GMRES iter {j + 1}: residual={residual:.3e}{extra}",
                    flush=True,
                )

            if true_residual is not None and true_residual <= conv_target:
                residual = true_residual
                true_converged = True
                break
            if lucky_breakdown and true_residual is not None:
                # exact-arithmetic breakdown but true residual still above tol:
                # the Krylov space is exhausted, stop with the honest residual
                residual = true_residual
                break

            # stagnation guard: track best residual seen; if it has not improved by
            # at least stagnation_rtol over stagnation_window consecutive iterations,
            # the response is effectively singular and further iterations only bloat
            # the solution MPS -> stop now with the honest (non-converged) residual.
            if residual < stag_best * (1.0 - self._stagnation_rtol):
                stag_best = residual
                stag_since = 0
            else:
                stag_since += 1
            if (self._stagnation_window
                    and j + 1 >= self._stagnation_min_iter
                    and stag_since >= self._stagnation_window):
                stagnated = True
                if self._verbose_solver:
                    print(f"  MPS-GMRES stagnation: residual flat at {residual:.3e} "
                          f"for {stag_since} iters -> stop at iter {j + 1}", flush=True)
                break

        assert y_best is not None
        t0 = time.perf_counter()
        correction = self.vector_linear_combination(
            [(float(y_best[i]), q[i]) for i in range(n_best)],
            label="SOL",
        )
        self._add_timing("gmres_final_combination", time.perf_counter() - t0)
        if x0 is None:
            solution = correction
        else:
            t0 = time.perf_counter()
            solution = self.vector_linear_combination(
                [(1.0, x0), (1.0, correction)],
                label="SOL-X0",
            )
            self._add_timing("initial_guess_solution_merge", time.perf_counter() - t0)
        if not true_converged:
            # Exited on max_iter or projected-only: report the honest residual
            # of the assembled correction against the (shifted) RHS.
            t_res = time.perf_counter()
            residual = rhs.add_scaled(
                self.matvec_mps(correction), -1.0, label="GMRES-FINALRES",
            ).norm()
            self._add_timing("gmres_true_residual_check",
                             time.perf_counter() - t_res)
        converged = residual <= conv_target
        info = 0 if converged else max_iter
        if len(q) >= n_best + 1:
            self._gmres_recycle_cache = {
                "q": list(q[:n_best + 1]),
                "h": np.array(h[:n_best + 1, :n_best], copy=True),
            }
        return solution, info, {
            "residual": residual,
            "relative_residual": residual / rhs_norm_reference,
            "rhs_norm": rhs_norm_reference,
            "initial_defect_norm": beta,
            "niter": n_best,
            "linear_solver": "gmres",
            "initial_guess": self._initial_guess,
            "stagnated": bool(stagnated),
            "timings_s": {
                **{k: float(v) for k, v in self._timings.items()},
                "gmres_total": float(time.perf_counter() - solve_t0),
            },
        }

    def bicgstab_mps(
        self,
        rhs: MPSKrylovVector,
        *,
        tol: float = 1.0e-8,
        max_iter: int = 30,
        verbose: bool = False,
    ):
        """Solve ``A x = rhs`` with a short-recurrence MPS BiCGSTAB solver.

        This optional path avoids the growing Arnoldi basis and the
        O(iteration^2) MPS orthogonalization cost of GMRES.  It is intended for
        large active spaces where MPS addition/overlap dominates wall time.
        """
        self._reset_timing()
        x0 = self.initial_guess_vector_mps(rhs)
        bnorm = rhs.norm()
        if bnorm < 1.0e-14:
            sol = self.zero_vector_mps("SOL-ZERO") if x0 is None else x0
            return sol, 0, {
                "residual": 0.0,
                "relative_residual": 0.0,
                "niter": 0,
                "linear_solver": "bicgstab",
                "timings_s": {},
                "initial_guess": self._initial_guess,
            }

        if x0 is None:
            x = self.zero_vector_mps("BICG-X0")
            r = rhs
        else:
            t0 = time.perf_counter()
            ax0 = self.matvec_mps(x0)
            r = rhs.add_scaled(ax0, -1.0, label="BICG-R0")
            x = x0
            self._add_timing("initial_guess_residual_build", time.perf_counter() - t0)

        residual = r.norm()
        conv_target = relative_residual_target(bnorm, tol)
        if residual <= conv_target:
            return x, 0, {
                "residual": residual,
                "relative_residual": residual / bnorm,
                "niter": 0,
                "linear_solver": "bicgstab",
                "timings_s": {k: float(v) for k, v in self._timings.items()},
                "initial_guess": self._initial_guess,
            }

        r_hat = r.scaled(1.0, label="BICG-RHAT")
        p = None
        v = self.zero_vector_mps("BICG-V0")
        rho_old = 1.0
        alpha = 1.0
        omega = 1.0
        n_done = 0
        solve_t0 = time.perf_counter()

        for it in range(1, max_iter + 1):
            rho_new = r_hat.inner(r)
            if abs(rho_new) < 1.0e-30:
                break
            if it == 1 or p is None:
                p = r
            else:
                beta_coeff = (rho_new / rho_old) * (alpha / omega)
                p = self.vector_linear_combination(
                    [
                        (1.0, r),
                        (beta_coeff, p),
                        (-beta_coeff * omega, v),
                    ],
                    label=f"BICG-P{it}",
                )

            t0 = time.perf_counter()
            v = self.matvec_mps(p)
            self._add_timing("bicgstab_matvec_total", time.perf_counter() - t0)
            denom = r_hat.inner(v)
            if abs(denom) < 1.0e-30:
                break
            alpha = rho_new / denom
            s = r.add_scaled(v, -alpha, label=f"BICG-S{it}")
            s_norm = s.norm()
            if s_norm <= conv_target:
                x = x.add_scaled(p, alpha, label=f"BICG-X{it}")
                residual = s_norm
                n_done = it
                break

            t0 = time.perf_counter()
            t_vec = self.matvec_mps(s)
            self._add_timing("bicgstab_matvec_total", time.perf_counter() - t0)
            tt = t_vec.inner(t_vec)
            if abs(tt) < 1.0e-30:
                break
            omega = t_vec.inner(s) / tt
            if abs(omega) < 1.0e-30:
                break
            x = self.vector_linear_combination(
                [(1.0, x), (alpha, p), (omega, s)],
                label=f"BICG-X{it}",
            )
            r = s.add_scaled(t_vec, -omega, label=f"BICG-R{it}")
            residual = r.norm()
            n_done = it
            self.timing.add("bicgstab_iter", 0.0, iter=it, residual=residual)
            if self._verbose_solver:
                print(
                    f"  MPS-BiCGSTAB iter {it}: residual={residual:.3e}",
                    flush=True,
                )
            if residual <= conv_target:
                break
            rho_old = rho_new

        converged = residual <= conv_target
        info = 0 if converged else max_iter
        return x, info, {
            "residual": residual,
            "relative_residual": residual / bnorm,
            "niter": n_done,
            "linear_solver": "bicgstab",
            "initial_guess": self._initial_guess,
            "timings_s": {
                **{k: float(v) for k, v in self._timings.items()},
                "bicgstab_total": float(time.perf_counter() - solve_t0),
            },
        }

    def cr_mps(
        self,
        rhs: MPSKrylovVector,
        *,
        tol: float = 1.0e-8,
        max_iter: int = 30,
        verbose: bool = False,
    ):
        """Solve ``A x = rhs`` with a short-recurrence conjugate-residual solver.

        The projected SA-CASSCF response operator is symmetric.  CR uses that
        symmetry to minimize the residual without building a full Arnoldi
        basis, which removes the O(iteration**2) MPS overlap cost that dominates
        large active-space GMRES solves.  The solver is conservative: it still
        reports convergence only from the explicit mixed orbital/MPS residual
        norm, so accuracy is controlled by the same ``tol`` criterion as GMRES.
        """
        self._reset_timing()
        x0 = self.initial_guess_vector_mps(rhs)
        bnorm = rhs.norm()
        if bnorm < 1.0e-14:
            sol = self.zero_vector_mps("SOL-ZERO") if x0 is None else x0
            return sol, 0, {
                "residual": 0.0,
                "relative_residual": 0.0,
                "niter": 0,
                "linear_solver": "cr",
                "timings_s": {},
                "initial_guess": self._initial_guess,
            }

        if x0 is None:
            x = self.zero_vector_mps("CR-X0")
            r = rhs
        else:
            t0 = time.perf_counter()
            ax0 = self.matvec_mps(x0)
            r = rhs.add_scaled(ax0, -1.0, label="CR-R0")
            x = x0
            self._add_timing("initial_guess_residual_build", time.perf_counter() - t0)

        residual = r.norm()
        conv_target = relative_residual_target(bnorm, tol)
        if residual <= conv_target:
            return x, 0, {
                "residual": residual,
                "relative_residual": residual / bnorm,
                "niter": 0,
                "linear_solver": "cr",
                "timings_s": {k: float(v) for k, v in self._timings.items()},
                "initial_guess": self._initial_guess,
            }

        p = r
        t0 = time.perf_counter()
        ap = self.matvec_mps(p)
        self._add_timing("cr_matvec_total", time.perf_counter() - t0)
        ap_ap = ap.inner(ap)
        n_done = 0
        solve_t0 = time.perf_counter()
        stag_best = residual
        stag_since = 0
        stagnated = False
        deadline = (solve_t0 + float(self._wall_budget_s)
                    if self._wall_budget_s else None)

        for it in range(1, max_iter + 1):
            if deadline is not None and time.perf_counter() > deadline:
                raise ResponseBudgetExceeded(
                    f"MPS-CR wall budget {self._wall_budget_s:.0f}s exceeded at "
                    f"iter {it} (residual {residual:.3e})",
                    residual=float(residual), niter=it,
                )
            if abs(ap_ap) < 1.0e-30:
                break
            alpha = r.inner(ap) / ap_ap
            x = x.add_scaled(p, alpha, label=f"CR-X{it}")
            r_next = r.add_scaled(ap, -alpha, label=f"CR-R{it}")
            residual = r_next.norm()
            n_done = it
            if verbose or self._verbose_solver:
                print(f"  MPS-CR iter {it}: residual={residual:.3e}", flush=True)
            if residual <= conv_target:
                r = r_next
                break
            # stagnation guard (see gmres_mps): break when a singular response
            # plateaus the residual, rather than iterate to max_iter.
            if residual < stag_best * (1.0 - self._stagnation_rtol):
                stag_best = residual
                stag_since = 0
            else:
                stag_since += 1
            if (self._stagnation_window
                    and it >= self._stagnation_min_iter
                    and stag_since >= self._stagnation_window):
                stagnated = True
                if self._verbose_solver:
                    print(f"  MPS-CR stagnation: residual flat at {residual:.3e} "
                          f"for {stag_since} iters -> stop at iter {it}", flush=True)
                r = r_next
                break

            t0 = time.perf_counter()
            ar_next = self.matvec_mps(r_next)
            self._add_timing("cr_matvec_total", time.perf_counter() - t0)
            beta = ar_next.inner(ap) / ap_ap
            p = self.vector_linear_combination(
                [(1.0, r_next), (-beta, p)],
                label=f"CR-P{it}",
            )
            ap = self.vector_linear_combination(
                [(1.0, ar_next), (-beta, ap)],
                label=f"CR-AP{it}",
            )
            ap_ap = ap.inner(ap)
            r = r_next

        converged = residual <= conv_target
        info = 0 if converged else max_iter
        return x, info, {
            "residual": residual,
            "relative_residual": residual / bnorm,
            "niter": n_done,
            "linear_solver": "cr",
            "initial_guess": self._initial_guess,
            "stagnated": bool(stagnated),
            "timings_s": {
                **{k: float(v) for k, v in self._timings.items()},
                "cr_total": float(time.perf_counter() - solve_t0),
            },
        }

    def solve_linear_mps(
        self,
        rhs: MPSKrylovVector,
        *,
        tol: float = 1.0e-8,
        max_iter: int = 30,
        verbose: bool = False,
    ):
        if self._linear_solver in {"gmres", "arnoldi"}:
            return self.gmres_mps(rhs, tol=tol, max_iter=max_iter, verbose=verbose)
        if self._linear_solver in {"bicgstab", "bi-cgstab", "bcgs"}:
            return self.bicgstab_mps(
                rhs, tol=tol, max_iter=max_iter, verbose=verbose,
            )
        if self._linear_solver in {"cr", "conjugate-residual", "conjugate_residual"}:
            return self.cr_mps(rhs, tol=tol, max_iter=max_iter, verbose=verbose)
        raise ValueError(f"Unknown MPS response linear_solver={self._linear_solver!r}")

    def solve_mps(self, state: int, tol: float = 1.0e-8,
                  max_iter: int = 30, verbose: bool = False):
        """Solve a state-gradient response equation with MPS Krylov vectors.

        The RHS and the GMRES CI Krylov vectors are represented as MPS objects.
        """
        rhs = self.build_rhs_mps(state)
        rhs, rhs_proj_meta = self.project_vector_ci_mps(
            rhs, label=f"RHS-G{state}-GAUGE", mode="all",
        )
        sol, info, meta = self.solve_linear_mps(
            rhs, tol=tol, max_iter=max_iter, verbose=verbose,
        )
        ci_mps, proj_meta = self.project_ci_mps_list(
            sol.ci_mps, label=f"SOL-G{state}-PROJ", mode="all",
        )
        meta = {
            **dict(meta),
            "rhs_max_root_overlap_before_projection": rhs_proj_meta[
                "max_root_overlap_before_projection"
            ],
            "rhs_max_root_overlap_after_projection": rhs_proj_meta[
                "max_root_overlap_after_projection"
            ],
            **proj_meta,
        }
        return sol.kappa, ci_mps, info, meta

    def solve_nac_mps(self, state_pair: tuple[int, int], tol: float = 1.0e-8,
                      max_iter: int = 30, verbose: bool = False):
        """Solve a NAC response equation with MPS Krylov vectors."""
        rhs = self.build_rhs_nac_mps(state_pair)
        rhs, rhs_proj_meta = self.project_vector_ci_mps(
            rhs,
            label=f"RHS-NAC{int(state_pair[0])}-{int(state_pair[1])}-GAUGE",
            mode="all",
        )
        sol, info, meta = self.solve_linear_mps(
            rhs, tol=tol, max_iter=max_iter, verbose=verbose,
        )
        ci_mps, proj_meta = self.project_ci_mps_list(
            sol.ci_mps,
            label=f"SOL-NAC{int(state_pair[0])}-{int(state_pair[1])}-PROJ",
            mode="all",
        )
        meta = {
            **dict(meta),
            "rhs_max_root_overlap_before_projection": rhs_proj_meta[
                "max_root_overlap_before_projection"
            ],
            "rhs_max_root_overlap_after_projection": rhs_proj_meta[
                "max_root_overlap_after_projection"
            ],
            **proj_meta,
        }
        return sol.kappa, ci_mps, info, meta
