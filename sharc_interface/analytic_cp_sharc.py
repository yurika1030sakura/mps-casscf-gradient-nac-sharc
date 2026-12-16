"""Analytic CP-CASSCF gradient + NAC backends for the SHARC PySCF interface.

This module provides two response routes used by the SHARC-facing PySCF
interface.  The projected-CI route wires the validated
``CPCASSCFResponseFCI`` solver into PySCF's SA-CASSCF gradient/NAC assembly.
The MPS-Krylov route uses ``CPDMRGCASSCFResponseMPSKrylov`` so the
active-space response RHS, Krylov vectors, transition densities, and
Lagrange assembly are represented by block2 MPS objects rather than dense
determinant arrays.

Why route through PySCF's `Gradients` / `NonAdiabaticCouplings` objects
instead of re-implementing the assembly?
  - PySCF already has battle-tested code for `get_ham_response`,
    `get_LdotJnuc`, etc.  We only swap the Lagrange solver step.
  - This is exactly the validation pattern used in
    `test_step4_baseline_gradient.py::test_G3_full_gradient_matches` and
    `test_step5b_nac_baseline.py::test_N3_full_nac_matches`, both of which
    verified bit-equivalent agreement with the pyscf reference.
  - The SHARC interface is unchanged between projected-CI validation and
    MPS-Krylov response modes: only the inner matvec/RHS and Lagrange
    assembly routines change.

Entry point:

    compute_grad_nac_analytic_cp(mc, gradient_states, nac_pairs, backend=...)
        -> {"grad": {state_idx: np.ndarray (natom, 3)},
            "nac":  {(I, J): np.ndarray (natom, 3)}}

Notes for the SHARC writer:
  - `gradient_states` is a list of 0-based state indices Θ.
  - `nac_pairs` is a list of 0-based (I, J) state pairs (ket, bra). The
    returned NAC follows pyscf's sign convention: the antisymmetric pair
    (J, I) = -(I, J) is NOT filled in here -- the caller does that when
    building the SHARC NAC matrix.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
from functools import reduce

_HERE = Path(__file__).resolve().parent
for _DEV_DIR in (
    _HERE / "dmrg_analytic_dev",
    _HERE.parent / "src" / "dmrg_analytic_dev",
):
    if _DEV_DIR.exists() and str(_DEV_DIR) not in sys.path:
        sys.path.insert(0, str(_DEV_DIR))

from cp_casscf_response import CPCASSCFResponseFCI  # noqa: E402
from cp_dmrg_response_mps_krylov import CPDMRGCASSCFResponseMPSKrylov  # noqa: E402


def _make_response(mc, backend: str = "newton_casscf") -> CPCASSCFResponseFCI:
    """Construct the response solver for the given converged SA-CASSCF object.

    Honours ``mc.weights`` if present; otherwise falls back to equal weights.
    """
    weights = getattr(mc, "weights", None)
    if weights is None:
        # Older pyscf versions store weights under a different attribute on
        # state-averaged solvers; fall back to equal weights.
        nstates = len(mc.ci) if isinstance(mc.ci, list) else 1
        weights = np.full(nstates, 1.0 / nstates)
    return CPCASSCFResponseFCI(mc, weights=np.asarray(weights), backend=backend)


def _make_mps_krylov_response(mc) -> CPDMRGCASSCFResponseMPSKrylov:
    """Construct the MPS-Krylov response solver from an MPSAsFCISolver run."""
    fcisolver = getattr(mc, "fcisolver", None)
    driver = getattr(fcisolver, "_driver", None)
    mpo = getattr(fcisolver, "_mpo", None)
    if driver is None or mpo is None or getattr(fcisolver, "_kets", None) is None:
        raise RuntimeError(
            "dmrg-response-mode=mps-krylov requires a converged "
            "MPSAsFCISolver with _driver, _mpo, and _kets populated."
        )
    weights = getattr(mc, "weights", None)
    if weights is None:
        nstates = len(mc.ci) if isinstance(mc.ci, list) else 1
        weights = np.full(nstates, 1.0 / nstates)
    phase_ci_list = None
    ci = getattr(mc, "ci", None)
    if isinstance(ci, (list, tuple)) and all(
        hasattr(x, "shape") and np.asarray(x).size > 1 for x in ci
    ):
        phase_ci_list = [np.asarray(x) for x in ci]
    return CPDMRGCASSCFResponseMPSKrylov(
        mc,
        driver,
        mpo,
        mps_states=list(fcisolver._kets),
        weights=np.asarray(weights),
        m_compress=int(
            getattr(
                fcisolver,
                "response_m_compress",
                getattr(fcisolver, "bond_dim", 500),
            )
        ),
        mps_fit_sweeps=int(getattr(fcisolver, "mps_fit_sweeps", 10)),
        mps_fit_tol=float(getattr(fcisolver, "mps_fit_tol", 1.0e-10)),
        mps_fit_cutoff=float(getattr(fcisolver, "mps_fit_cutoff", 0.0)),
        mps_fit_rank_policy=str(getattr(fcisolver, "mps_fit_rank_policy", "input")),
        reference_residual_mode=str(getattr(fcisolver, "reference_residual_mode", "difference")),
        reference_residual_fit=str(getattr(fcisolver, "reference_residual_fit", "legacy")),
        reference_residual_svd_sweeps=getattr(fcisolver, "reference_residual_svd_sweeps", 20),
        reference_residual_svd_tol=getattr(fcisolver, "reference_residual_svd_tol", 1e-18),
        certificate_norm_mode=str(getattr(fcisolver, "certificate_norm_mode", "fitted")),
        certificate_norm_max_bytes=getattr(fcisolver, "certificate_norm_max_bytes", 2**30),
        initial_guess=str(getattr(fcisolver, "response_initial_guess", "zero")),
        initial_guess_sweeps=int(
            getattr(fcisolver, "response_initial_guess_sweeps", 4)
        ),
        initial_guess_tol=float(
            getattr(fcisolver, "response_initial_guess_tol", 1.0e-6)
        ),
        initial_guess_proj_weight=float(
            getattr(fcisolver, "response_initial_guess_proj_weight", 20.0)
        ),
        linear_solver=str(getattr(fcisolver, "response_linear_solver", "gmres")),
        mps_only=True,
        phase_ci_list=phase_ci_list,
    )


def _state_energies(mc, cp=None, min_size: int = 1):
    for attr in ("e_states", "e_tot"):
        try:
            val = getattr(mc, attr)
        except Exception:
            continue
        if val is not None:
            arr = np.asarray(val, dtype=float).ravel()
            if arr.size >= min_size:
                return arr
    if cp is not None:
        cp._build_hcc_state_cache()
        arr = np.asarray(cp._eci0_mps_cache, dtype=float)
        if arr.size >= min_size:
            return arr
    raise RuntimeError("Could not determine state energies for NAC scaling.")


def _gradient_one_state(mc, cp: CPCASSCFResponseFCI, state: int,
                        tol: float, max_iter: int) -> np.ndarray:
    """Compute analytic SA-CASSCF nuclear gradient for `state` using our CP solver.

    Mirrors `test_step4_baseline_gradient.py::test_G3_full_gradient_matches`.
    """
    from pyscf.grad import sacasscf as sacasscf_grad

    grad_obj = sacasscf_grad.Gradients(mc)

    # Solve the CP-CASSCF response with our solver
    kappa, v_list, info = cp.solve(state=state, tol=tol, max_iter=max_iter)
    if info != 0:
        # GMRES did not declare convergence; we still proceed -- pyscf would
        # have warned similarly. The caller can decide.
        print(f"[analytic_cp_sharc] WARNING: CP-CASSCF gradient GMRES "
              f"info={info} for state {state}", flush=True)
    Lvec_mine = grad_obj.pack_uniq_var(kappa, v_list)

    # Monkey-patch solve_lagrange so pyscf's kernel uses our Lvec
    def _fake_solve(*args, **kwargs):
        bvec = grad_obj.get_wfn_response(state=state)
        Aop, Adiag = grad_obj.get_Aop_Adiag(state=state)
        return True, Lvec_mine, bvec, Aop, Adiag
    grad_obj.solve_lagrange = _fake_solve

    de = grad_obj.kernel(state=state)
    return np.asarray(de)


def _gradient_one_state_mps_krylov(
    mc,
    cp: CPDMRGCASSCFResponseMPSKrylov,
    state: int,
    tol: float,
    max_iter: int,
    precomputed_z=None,
) -> np.ndarray:
    """Compute a gradient using MPS-Krylov response and MPS Lagrange assembly.

    If ``precomputed_z=(kappa, lci_mps)`` is supplied, the internal response solve
    is skipped and the gradient is assembled directly from that z-vector (e.g. a
    response solved by the sweep-localized Schur backend).  This lets us assemble
    the physical gradient g and compare g.q to FD even when the response carries a
    loose true-residual -- the gradient contraction is far less sensitive to the
    high-rank CI tail than the full residual.
    """
    from pyscf.grad import sacasscf as sacasscf_grad
    from pyscf.grad import casscf as casscf_grad
    from pyscf import lib

    grad_obj = sacasscf_grad.Gradients(mc)
    mf_grad = mc._scf.nuc_grad_method()
    if precomputed_z is not None:
        kappa, lci_mps = precomputed_z
        info, meta = 0, {"source": "precomputed"}
    else:
        kappa, lci_mps, info, meta = cp.solve_mps(
            state=state, tol=tol, max_iter=max_iter,
        )
    if info != 0:
        print(
            "[analytic_cp_sharc] WARNING: MPS-Krylov gradient response "
            f"info={info}, residual={meta.get('residual')} for state {state}",
            flush=True,
        )
    cp._last_response_info = {
        "kind": "gradient",
        "state": int(state),
        "info": int(info),
        **dict(meta),
    }
    cache = cp._build_eris_cache()
    eris = cache["eris"]
    casdm1 = cache["casdm1_per"][state]
    casdm2 = cache["casdm2_per"][state]
    fcasscf = grad_obj.make_fcasscf(state)
    fcasscf_grad = casscf_grad.Gradients(fcasscf)
    fcasscf_grad._finalize = lambda: None

    def _make_rdm12(*args, **kwargs):
        return casdm1, casdm2

    with lib.temporary_env(
        fcasscf.fcisolver,
        make_rdm12=_make_rdm12,
        make_rdm1=lambda *args, **kwargs: casdm1,
        make_rdm2=lambda *args, **kwargs: casdm2,
    ):
        ham = fcasscf_grad.kernel(
            mo_coeff=mc.mo_coeff, ci=None, atmlst=None, verbose=0,
        )
    ldot = cp.LdotJnuc_mps(
        kappa, lci_mps, mo_coeff=mc.mo_coeff, ci=mc.ci,
        eris=eris, mf_grad=mf_grad, verbose=0,
    )
    return np.asarray(ham + ldot)


def _nac_one_pair(mc, cp: CPCASSCFResponseFCI, state_pair: tuple,
                  tol: float, max_iter: int) -> np.ndarray:
    """Compute analytic SA-CASSCF NAC for state pair (ket, bra) using our CP solver.

    Mirrors `test_step5b_nac_baseline.py::test_N3_full_nac_matches`.
    """
    from pyscf.nac import sacasscf as nac_sacasscf

    nac_obj = nac_sacasscf.NonAdiabaticCouplings(mc)
    ket, bra = int(state_pair[0]), int(state_pair[1])

    kappa, v_list, info = cp.solve_nac((ket, bra), tol=tol, max_iter=max_iter)
    if info != 0:
        print(f"[analytic_cp_sharc] WARNING: CP-CASSCF NAC GMRES info={info} "
              f"for pair ({ket},{bra})", flush=True)
    Lvec_mine = nac_obj.pack_uniq_var(kappa, v_list)

    def _fake_solve(*args, **kwargs):
        bvec = nac_obj.get_wfn_response(state=(ket, bra))
        Aop, Adiag = nac_obj.get_Aop_Adiag(state=(ket, bra))
        return True, Lvec_mine, bvec, Aop, Adiag
    nac_obj.solve_lagrange = _fake_solve

    de = nac_obj.kernel(state=(ket, bra))
    return np.asarray(de)


def _nac_one_pair_mps_krylov(
    mc,
    cp: CPDMRGCASSCFResponseMPSKrylov,
    state_pair: tuple,
    tol: float,
    max_iter: int,
    precomputed_z=None,
) -> np.ndarray:
    """Compute a NAC using MPS-Krylov response and MPS Lagrange assembly.

    ``precomputed_z=(kappa, lci_mps)`` has the same meaning as for the gradient
    assembler: no second response solve is performed, so a caller can bind the
    returned NAC value to the exact vector that passed its residual certificate.
    """
    from pyscf.nac import sacasscf as nac_sacasscf
    from pyscf.grad import casscf as casscf_grad
    from pyscf import lib

    nac_obj = nac_sacasscf.NonAdiabaticCouplings(mc)
    ket, bra = int(state_pair[0]), int(state_pair[1])
    mf_grad = mc._scf.nuc_grad_method()
    if precomputed_z is not None:
        kappa, lci_mps = precomputed_z
        info, meta = 0, {"source": "precomputed"}
    else:
        kappa, lci_mps, info, meta = cp.solve_nac_mps(
            (ket, bra), tol=tol, max_iter=max_iter,
        )
    if info != 0:
        print(
            "[analytic_cp_sharc] WARNING: MPS-Krylov NAC response "
            f"info={info}, residual={meta.get('residual')} for pair "
            f"({ket},{bra})",
            flush=True,
        )
    cp._last_response_info = {
        "kind": "nac",
        "pair": [int(ket), int(bra)],
        "info": int(info),
        **dict(meta),
    }
    cache = cp._build_eris_cache()
    eris = cache["eris"]
    tdm1, tdm2 = cp._state_transition_rdm_mps(bra, ket)
    castm1 = 0.5 * (tdm1 + tdm1.T)
    castm2 = 0.5 * (tdm2 + tdm2.transpose(1, 0, 3, 2))

    fcisolver_attr = {
        "make_rdm12": lambda *args, **kwargs: (castm1, castm2),
        "make_rdm1": lambda *args, **kwargs: castm1,
        "make_rdm2": lambda *args, **kwargs: castm2,
    }
    fcasscf = nac_obj.make_fcasscf(
        state=ket, fcisolver_attr=fcisolver_attr,
    )
    fcasscf_grad = casscf_grad.Gradients(fcasscf)
    ham = nac_sacasscf.grad_elec_active(
        fcasscf_grad, mo_coeff=mc.mo_coeff, ci=None,
        eris=eris, mf_grad=mf_grad, verbose=0,
    )
    if not getattr(nac_obj, "use_etfs", False):
        # Same CSF term as pyscf.nac.sacasscf.nac_csf, using the MPS
        # transition 1-RDM rather than direct_spin1.trans_rdm1.
        ncore, ncas = mc.ncore, mc.ncas
        mo_cas = mc.mo_coeff[:, ncore:][:, :ncas]
        tm1 = reduce(np.dot, (mo_cas, tdm1.conj().T - tdm1, mo_cas.conj().T))
        e_states = _state_energies(mc, cp, min_size=max(ket, bra) + 1)
        ham += nac_sacasscf._nac_csf(
            mc.mol, mf_grad, tm1, getattr(nac_obj, "atmlst", None),
        ) * (e_states[bra] - e_states[ket])
    ldot = cp.LdotJnuc_mps(
        kappa, lci_mps, mo_coeff=mc.mo_coeff, ci=mc.ci,
        eris=eris, mf_grad=mf_grad, verbose=0,
    )
    de = np.asarray(ham + ldot)
    if not getattr(nac_obj, "mult_ediff", False):
        e_states = _state_energies(mc, cp, min_size=max(ket, bra) + 1)
        de = de / (e_states[bra] - e_states[ket])
    return de


def assemble_grad_nac_from_mps_responses(
    mc,
    cp: CPDMRGCASSCFResponseMPSKrylov,
    responses: dict,
    *,
    gradient_states=(),
    nac_pairs=(),
):
    """Assemble derivatives from already solved MPS response vectors.

    ``responses`` is keyed by ``("grad", state)`` and ``("nac", (I, J))``;
    each value must be an :class:`MPSKrylovVector` owned by ``cp``.  This small
    public bridge is deliberately separate from the solver so production code
    can certify a response first and only then release a derivative assembled
    from that same vector.
    """
    out = {"grad": {}, "nac": {},
           "diagnostics": {"source": "precomputed_certified_responses"}}

    def _get(key):
        if key not in responses:
            raise KeyError(f"missing precomputed response {key!r}")
        z = responses[key]
        if getattr(z, "owner", None) is not cp:
            raise ValueError(f"response {key!r} belongs to a different operator")
        return z

    for state in gradient_states:
        state = int(state)
        z = _get(("grad", state))
        out["grad"][state] = _gradient_one_state_mps_krylov(
            mc, cp, state, tol=0.0, max_iter=0,
            precomputed_z=(z.kappa, z.ci_mps),
        )

    for pair in nac_pairs:
        pair = tuple(int(x) for x in pair)
        z = _get(("nac", pair))
        out["nac"][pair] = _nac_one_pair_mps_krylov(
            mc, cp, pair, tol=0.0, max_iter=0,
            precomputed_z=(z.kappa, z.ci_mps),
        )
    return out


def compute_grad_nac_analytic_cp(mc, gradient_states=None, nac_pairs=None,
                                 backend: str = "newton_casscf",
                                 tol: float = 1e-8, max_iter: int = 500,
                                 require_certified: bool = False):
    """Compute SA-CASSCF nuclear gradients and NAC vectors via analytic CP-CASSCF.

    Parameters
    ----------
    mc :
        Converged state-averaged CASSCF object (`pyscf.mcscf.CASSCF`).
    gradient_states : iterable[int] | None
        0-based state indices for which to return ∇E_Θ.
    nac_pairs : iterable[(int, int)] | None
        0-based (ket, bra) pairs for which to return ⟨Λ|∂/∂R|Θ⟩.
    backend : str
        Backend for `CPCASSCFResponseFCI`. Default "newton_casscf" (FCI fallback,
        bit-equivalent to pyscf for sub-DMRG CAS sizes).
    tol : float
        GMRES residual tolerance for the response equations.
    max_iter : int
        Maximum GMRES iterations.
    require_certified : bool
        On the MPS path, withhold every requested property if the reference,
        response certificates or Cartesian arrays fail qualification. The
        default retains the low-level diagnostic API; dynamics must enable it.

    Returns
    -------
    dict with keys "grad" and "nac":
        grad : {state_idx: np.ndarray(natom, 3)}
        nac  : {(I, J):     np.ndarray(natom, 3)}
    """
    gradient_states = list(gradient_states or [])
    nac_pairs = [tuple(p) for p in (nac_pairs or [])]

    response_mode = str(backend).strip().lower()
    use_mps_krylov = response_mode in {
        "mps-krylov", "mps_krylov", "mps-native", "mps_native",
    }
    if response_mode in {"projected-ci", "projected_ci", "fci-projected",
                         "fci_projected"}:
        backend = "newton_casscf"
    if require_certified:
        if not use_mps_krylov:
            raise ValueError("Certified dispatch requires the MPS response backend")
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("Certified response tolerance must be finite and positive")
        if not isinstance(mc.converged, (bool, np.bool_)) or not mc.converged:
            raise RuntimeError("No dynamics derivatives: electronic reference did not converge")
        from reference_stationarity import stored_reference_orbital_gradient
        gnorm = float(np.linalg.norm(stored_reference_orbital_gradient(mc)))
        limit = getattr(mc, "conv_tol_grad", None)
        limit = float(limit if limit is not None else np.sqrt(mc.conv_tol))
        if not np.isfinite(limit) or limit <= 0 or not np.isfinite(gnorm) or gnorm > limit:
            raise RuntimeError("No dynamics derivatives: orbital stationarity not established")
        nroots = len(mc.ci) if isinstance(mc.ci, (list, tuple)) else 1
        requested = gradient_states + [s for pair in nac_pairs for s in pair]
        if not requested or any(isinstance(s, (bool, np.bool_)) or
                not isinstance(s, (int, np.integer)) or not 0 <= s < nroots
                for s in requested) or any(len(p) != 2 or p[0] == p[1] for p in nac_pairs):
            raise ValueError("Invalid requested derivative states")
        energies = _state_energies(mc, min_size=nroots)
        if not np.isfinite(energies).all():
            raise RuntimeError("No dynamics derivatives: nonfinite state energy")

    cp = _make_mps_krylov_response(mc) if use_mps_krylov else _make_response(
        mc, backend=backend,
    )

    if require_certified:
        from auto_response import compute_all_responses_certified
        solved = compute_all_responses_certified(
            cp, gradient_states=gradient_states, nac_pairs=nac_pairs,
            tol=tol, cert_tol=tol, max_iter=max_iter)
        failed = {str(key): cert.to_dict() for key, (_z, cert) in solved.items()
                  if not cert.converged or cert.health().overall == "FAIL"}
        required = {("grad", int(s)) for s in gradient_states} | {
            ("nac", tuple(int(x) for x in pair)) for pair in nac_pairs}
        if failed or not required.issubset(solved):
            raise RuntimeError(f"No dynamics derivatives: response qualification failed: {failed}")
        values = assemble_grad_nac_from_mps_responses(
            mc, cp, {key: z for key, (z, _cert) in solved.items()},
            gradient_states=gradient_states, nac_pairs=nac_pairs)
        if not set(gradient_states).issubset(values["grad"]) or not set(nac_pairs).issubset(values["nac"]):
            raise RuntimeError("No dynamics derivatives: requested Cartesian property missing")
        for kind in ("grad", "nac"):
            for value in values[kind].values():
                if np.shape(value) != (mc.mol.natm, 3) or not np.isfinite(value).all():
                    raise RuntimeError("No dynamics derivatives: malformed Cartesian property")
        values["diagnostics"] = {"grad": {}, "nac": {}}
        for (kind, key), (_z, cert) in solved.items():
            values["diagnostics"][kind][key] = cert.to_dict()
        return values

    out = {"grad": {}, "nac": {}, "diagnostics": {"grad": {}, "nac": {}}}

    for state in gradient_states:
        if use_mps_krylov:
            out["grad"][int(state)] = _gradient_one_state_mps_krylov(
                mc, cp, int(state), tol=tol, max_iter=max_iter,
            )
            out["diagnostics"]["grad"][int(state)] = dict(
                getattr(cp, "_last_response_info", {})
            )
        else:
            out["grad"][int(state)] = _gradient_one_state(
                mc, cp, int(state), tol=tol, max_iter=max_iter,
            )

    for pair in nac_pairs:
        if use_mps_krylov:
            out["nac"][(int(pair[0]), int(pair[1]))] = _nac_one_pair_mps_krylov(
                mc, cp, (int(pair[0]), int(pair[1])),
                tol=tol, max_iter=max_iter,
            )
            out["diagnostics"]["nac"][
                (int(pair[0]), int(pair[1]))
            ] = dict(getattr(cp, "_last_response_info", {}))
        else:
            out["nac"][(int(pair[0]), int(pair[1]))] = _nac_one_pair(
                mc, cp, (int(pair[0]), int(pair[1])),
                tol=tol, max_iter=max_iter)

    return out


# --------------------------------------------------------------------------
# SHARC integration helpers (consume qmin / fill SHARC-shaped result arrays)
# --------------------------------------------------------------------------

def _statemap_to_zero_based_state(qmin, sharc_state_index: int) -> int:
    """Map SHARC's 1-based statemap index → 0-based PySCF FCI root index."""
    mult, state, _ms = qmin["statemap"][sharc_state_index]
    # PySCF FCI root index is (state - 1) within that multiplicity
    return state - 1


def fill_grad_nac_arrays(solver, qmin, results: dict):
    """Fill in qmin-shaped grad / nacdr arrays from analytic CP results.

    Parameters
    ----------
    solver : converged SA-CASSCF solver (the `solver` returned by gen_solver)
    qmin   : the SHARC qmin dict (statemap, gradmap, nacmap, natom, nmstates)
    results : output dict of `compute_grad_nac_analytic_cp`

    Returns
    -------
    grad_list, nac_array, err
        Same shapes that `get_grad` / `get_nac` produce in SHARC_PYSCF_ext.py.
    """
    nmstates = qmin["nmstates"]
    natom = qmin["natom"]
    zerograd = np.zeros((natom, 3))

    # ---- gradient list ordered by SHARC statemap ----
    grad_list = []
    for i in sorted(qmin["statemap"]):
        mult, state, _ms = tuple(qmin["statemap"][i])
        if (mult, state) in qmin["gradmap"]:
            zb = state - 1
            de = results["grad"].get(zb)
            if de is None:
                grad_list.append(zerograd)
            else:
                grad_list.append(np.asarray(de))
        else:
            grad_list.append(zerograd)

    # ---- nac array (nmstates x nmstates x natom x 3) ----
    nac = np.zeros((nmstates, nmstates, natom, 3))
    for i in sorted(qmin["statemap"]):
        for j in sorted(qmin["statemap"]):
            m1, s1, ms1 = tuple(qmin["statemap"][i])
            m2, s2, ms2 = tuple(qmin["statemap"][j])
            if m1 != m2 or ms1 != ms2 or s1 == s2:
                continue
            if (m1, s1, m2, s2) not in qmin["nacmap"]:
                continue
            bra_zb = i - 1
            ket_zb = j - 1
            # We may have computed (bra_zb, ket_zb) or (ket_zb, bra_zb)
            if (bra_zb, ket_zb) in results["nac"]:
                de = results["nac"][(bra_zb, ket_zb)]
            elif (ket_zb, bra_zb) in results["nac"]:
                de = -results["nac"][(ket_zb, bra_zb)]
            else:
                continue
            nac[bra_zb, ket_zb] = de
            nac[ket_zb, bra_zb] = -de

    return grad_list, nac, 0
