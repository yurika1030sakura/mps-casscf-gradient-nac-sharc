"""Atomic per-iteration checkpoint/restart for the CP response solve.

WHY THIS EXISTS
---------------
One orbital-GMRES iteration of the production Schur response solve
(6m CAS(22,18)/def2-SVP/SA-3) costs ~20156 s of wall and one H_CC^-1 Schur
apply.  A measured production solve needed five of them (residuals
6.381e-2, 2.884e-2, 7.726e-3, 2.314e-3, 4.142e-4 at wall 17972/35106/55769/
76485/98598 s).  Without checkpointing, a walltime kill or a preemption at
t=98598 s discards ~650 core-h and every one of those five applies.  At 1460
labels that failure mode is not survivable, so the solve must be able to stop
and resume at iteration granularity.

WHAT IS PERSISTED
-----------------
After EVERY orbital-GMRES iteration (and after every completed Schur apply,
which is the expensive event inside an iteration):

* ``kappa``       -- the current orbital response iterate, packed (uniq-var).
* ``ci``          -- the CI response slots.  They are block2 MPS objects, so
                     what is stored is a *reference*: the driver scratch
                     directory plus stable per-slot tags written with
                     ``DMRGDriver.copy_mps``, reloadable by
                     ``DMRGDriver.load_mps``.  Reload is verified, never
                     trusted (see FAIL-CLOSED).
* ``iteration``   -- the GMRES iteration index and the Schur-apply count.
* residual history-- the per-iteration GMRES residual sequence.
* the Schur apply log ``(x_j, S x_j)`` -- the only expensive objects in the
  orbital loop.  Replaying it reconstructs the SAME Krylov space without
  paying for the applies again, so a resume continues one Arnoldi cycle
  instead of restarting it (restarted GMRES is a different algorithm and
  would change the answer).
* a full identity block -- see below.

IDENTITY (RELOAD ONLY ON A MATCH)
---------------------------------
``identity`` carries the active space (ncas/nelec/nstates), the orbital
rotation actually used (sha256 of the MO coefficient matrix), the geometry
hash, the basis, charge/spin, the bond-dimension settings (m_compress and
every CI schedule), the SA weights, every resolved solver setting, and the
sha256 of each runtime code file that defines the solve (the same file set the
go/no-go aggregator fingerprints, plus this module).  Comparison is strict:
discrete fields byte-for-byte, floats bit-for-bit.  Any mismatch REFUSES the
resume and names the field that differed.

``physics`` carries quantities the resuming process must recompute (the SA
active energies and the RHS orbital block).  A rebuilt reference need not be
bit-identical, so these are compared against explicit, recorded thresholds
(default 1e-7 Eh on the energies, the project's own reference-identity gate,
and 1e-8 relative on the RHS).  Beyond threshold the resume is refused.

WHAT DEFINES THE ANSWER (the audit, so it can be re-checked)
------------------------------------------------------------
``solve_state_sweep_schur``'s signature is not the whole input.  Both halves
were audited on 2026-08-22 after an adversarial pass resumed across a negated
right-hand side and got back a kappa with 200% relative error.

SIGNATURE -- 24 parameters.  All but three are in ``solver_settings``:

  in solver_settings   orb_tol, orb_max_iter, ci_sweeps, ci_tol, solver_type,
                       proj_weight, residual_tol, ci_m_loop, ci_schedule_final,
                       ci_noises_final, kappa_only, hcc_weight_scaling,
                       ci_inner_solver, ci_thrds, ci_cr_rtol, ci_cr_max_iter,
                       ci_proj_all_roots
  pinned elsewhere     rhs             -> $.rhs (hashed, BOTH blocks)
                       perturbation_id -> $.perturbation_id
                       state           -> $.state
  inert                verbose (logging), checkpoint_path (where to write),
                       checkpoint_resume (whether to read), deadline_ts (when
                       to stop), checkpoint_options (store construction)

  ``rhs`` was the hole.  It was absent from ``solver_settings`` and the only
  RHS check was two SCALARS -- ``b_kappa_norm`` and ``b_norm`` -- which a sign
  flip leaves bit-identical.  ``test_response_checkpoint.py`` asserts the
  "absent" list is EMPTY and stays empty when a parameter is added.

OBJECT -- twelve more knobs the solve reads off ``obj``, none of them in the
identity block before this audit, every one of which changes the answer:

  _linear_solver               selects the outer solver (gmres/bicgstab/cr)
  _initial_guess               selects the starting vector
  _initial_guess_sweeps        \
  _initial_guess_tol            |  how the starting vector is built
  _initial_guess_proj_weight   /
  _mps_fit_sweeps              \  MPS fitting accuracy used by EVERY
  _mps_fit_tol                 /  _combine_mps in the Krylov recursion
  _stagnation_rtol             \  the early-exit criteria that decide how
  _stagnation_window            |  many iterations run at all
  _stagnation_min_iter         /
  backend                      the response formulation
  _phase_ci_list               the SA phase convention (pinned by hash)

  ``object_identity`` snapshots them by DENYLIST, not allowlist, so a knob
  added later is pinned automatically.  Forgetting a denylist entry costs a
  spurious REFUSAL; forgetting an allowlist entry would cost a silent
  ACCEPTANCE.  Denied: pure mechanics (``_verbose_solver``, ``_wall_budget_s``,
  ``_tag_counter``, ``_timings``, ``timing``) and anything whose name contains
  "cache" -- a cache is derived from pinned inputs, and whether it is populated
  depends on how many solves this process has already run, so pinning it would
  refuse legitimate resumes without adding information.  ``_eci0_mps_cache`` is
  the one cache that IS an input, and it is pinned in ``physics``.

  Verified against the production pattern (``mps_gonogo_certified.py`` solves
  states 0,1,2 on ONE object): state 0's and state 1's identities differ ONLY at
  ``$.state`` and ``$.rhs.*``; neither drifts across a completed solve, so a
  requeue resumes and the multi-state loop does not refuse itself.

FAIL-CLOSED
-----------
Checkpoint reuse can only make the solve CHEAPER, never make a wrong answer
acceptable:

1. Replay serves a logged apply only when the requested vector matches the
   logged input to ``replay_rtol`` (default 1e-10 relative).  The first miss
   ends the replay for good; the rest of the solve is computed.
2. Every replayed iteration's GMRES residual is compared with the residual the
   original run recorded at the same index.  A deviation beyond
   ``resid_rtol`` means the replay is not reproducing the original run, so the
   replay stops there (or raises, with ``on_replay_divergence="raise"``).
3. The solve's accepted answer is always re-arbitrated by the true residual
   against the freshly built global operator (``obj.matvec_mps``), computed
   after any reuse.  A stale checkpoint can therefore only cost a certificate
   failure, never a silently accepted label.

The walltime guard (``deadline_ts``) stops before starting an apply that would
not finish, writes a fresh checkpoint, and raises
:class:`ResponseDeadlineReached` -- a clean stop, not a kill mid-write.

Atomicity: every write goes to ``<path>.tmp.<pid>.npz``, is flushed and
fsynced, the previous generation is rotated to ``<path>.prev.npz``, and only
then is the temp file ``os.replace``d into place.  A SIGKILL at any instant
leaves either the previous generation or the new one, never a partial file.

Sidecar for large write-once arrays: the dense orbital Hessian ``M_OO`` is
``n_orb x n_orb``, and production 6m CAS(22,18)/def2-SVP has
``n_orb = 19347`` (ncore 61, ncas 18, nmo 310), i.e. ~3.0 GB.  Rewriting that
after every apply would itself be the overhead.  Such arrays go to a
write-once sidecar ``<path>.hoo.npz`` guarded by a recorded sha256, and only
when they fit under ``hoo_max_bytes`` (default 512 MiB, so production skips
it by default).  Skipping it is safe, not merely tolerable: a recomputed
``M_OO`` perturbs the Arnoldi vectors at the 1e-15 level, far inside
``replay_rtol = 1e-10``, so the replay still serves every logged apply.  The
sidecar only removes that last uncertainty when it is cheap to.

CLI::

    python response_checkpoint.py inspect <checkpoint.npz>
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import socket
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

CHECKPOINT_FORMAT = "response-schur-checkpoint/1"

#: Runtime code whose content defines the solve.  The first five are exactly
#: ``ENGINE_RUNTIME_PATHS`` from the project's own go/no-go aggregator
#: (``response_recovery/aggregate_mps_gonogo_ab.py``), so a checkpoint is gated
#: on the same code fingerprint the A/B verdict is gated on; this module is
#: appended because it too can change what a resume computes.
RUNTIME_CODE_PATHS = (
    "src/dmrg_analytic_dev/reference_residual_fit.py",
    "src/dmrg_analytic_dev/response_contract.py",
    "sharc_interface/analytic_cp_sharc.py",
    "src/dmrg_analytic_dev/sweep_coupled_response.py",
    "src/dmrg_analytic_dev/certified_response.py",
    "src/dmrg_analytic_dev/cp_dmrg_response_mps_krylov.py",
    "benchmarks/large_active_space/run_cas_directional_fd.py",
    "src/dmrg_analytic_dev/response_checkpoint.py",
)

REPO_ROOT = Path(__file__).resolve().parents[2]

# CONTRACT thresholds.  These are CEILINGS, not defaults: ``ResponseCheckpoint``
# clamps every caller-supplied value to them (see ``_clamp_tolerances``), so a
# caller, a CLI, an environment variable or a config file can only ever make the
# gate TIGHTER.  A threshold a caller can relax is not a threshold -- the
# adversarial pass got a 1.0 Eh energy shift and a 10x RHS through by passing
# ``energy_atol=1e3, rhs_rtol=1e3``, and that is now impossible.
#
# They are also RE-CHECKED AT READ TIME against the values recorded in the
# checkpoint on disk: an artifact outlives the process that wrote it, so a
# checkpoint written by a build whose ceilings were looser than this one's is
# refused rather than trusted.
MAX_ENERGY_ATOL = 1.0e-7         # Eh; the project's reference-identity gate
MAX_RHS_RTOL = 1.0e-8            # relative, on the RHS (see RHS_VECTOR_RTOL)
MAX_REPLAY_RTOL = 1.0e-10        # relative, on a replayed apply's input vector
MAX_RESID_RTOL = 1.0e-6          # relative, on a replayed iteration's residual

# Backwards-compatible aliases: these were the DEFAULT_* names when they were
# merely defaults.  They are the same numbers, now enforced as ceilings.
DEFAULT_ENERGY_ATOL = MAX_ENERGY_ATOL
DEFAULT_RHS_RTOL = MAX_RHS_RTOL
DEFAULT_REPLAY_RTOL = MAX_REPLAY_RTOL
DEFAULT_RESID_RTOL = MAX_RESID_RTOL

#: Relative deviation allowed between the FULL stored RHS and the FULL rebuilt
#: RHS, elementwise (``||b_new - b_stored|| / max(||b_stored||, ||b_new||)``).
#: NOT a kwarg and NOT reachable from any caller: it is the only path by which
#: an ``$.rhs`` hash mismatch can be re-admitted, and it exists because a
#: resuming process rebuilds the DMRG reference and so rebuilds the RHS, which
#: need not be bit-identical.  It is direction-sensitive, which two scalar norms
#: were not: a negated RHS scores 2.0 here and is refused.
RHS_VECTOR_RTOL = 1.0e-8

#: The keys ``rhs_fingerprint`` puts in ``$.rhs``.  An ``$.rhs`` block that does
#: not carry all of them cannot pin a right-hand side, so it cannot carry a
#: solve -- and it must not be able to satisfy one either.  Enumerated here (not
#: inferred from whatever the block happens to contain) so that DROPPING a key
#: is a refusal instead of a downgrade: the previous hole was that two EMPTY
#: ``$.rhs`` blocks compared equal, which skipped the structural check, the hash
#: check and the elementwise comparison in one step and reproduced the original
#: 200%-error resume.
RHS_IDENT_REQUIRED_KEYS = ("kind", "kappa_sha256", "kappa_size", "n_ci_slots",
                           "n_reference_states", "ci_fingerprint_sha256",
                           "ci_fingerprint_size")

#: ``$.rhs.kind`` of an identity built for READING a checkpoint rather than for
#: solving.  ``build_identity(for_inspection=True)`` stamps it, and it is refused
#: by every resume and every save.  An inspector needs to open a store; it never
#: needs to bank or adopt applies, so the two needs are split here rather than
#: sharing one permissive default.
RHS_KIND_INSPECTION_ONLY = "absent/inspection-only/1"


def rhs_identity_defect(rhs_block) -> Optional[str]:
    """Why this ``$.rhs`` block may not carry a solve, or ``None`` if it may.

    Called at WRITE time (``save``) and again at READ time (``load``) on BOTH
    sides -- this run's identity and the one recorded in the checkpoint -- so a
    checkpoint written before the RHS lived inside the identity, or hand-edited
    to drop it, is refused rather than matched against an equally empty block.
    """
    if rhs_block is None:
        return ("$.rhs is absent: this identity pins no right-hand side, so a "
                "resume could not tell one perturbation from another at the "
                "same state")
    if not isinstance(rhs_block, dict):
        return f"$.rhs is not a mapping ({type(rhs_block).__name__})"
    if not rhs_block:
        return ("$.rhs is empty: an empty right-hand side block matches every "
                "other empty one, which skips the structural, hash and "
                "elementwise RHS checks together")
    if rhs_block.get("kind") == RHS_KIND_INSPECTION_ONLY:
        return (f"$.rhs.kind is {RHS_KIND_INSPECTION_ONLY!r}: this identity was "
                f"built for inspection and may never carry or adopt a solve")
    missing = [k for k in RHS_IDENT_REQUIRED_KEYS if k not in rhs_block]
    if missing:
        return (f"$.rhs is not a right-hand-side fingerprint: missing "
                f"{', '.join(missing)}")
    # Present-but-vacuous is the same hole wearing the required keys: a null or
    # empty hash pins nothing, and two of them would match each other.
    for key in ("kappa_sha256", "ci_fingerprint_sha256"):
        v = rhs_block.get(key)
        if not isinstance(v, str) or len(v) != 64 or any(
                c not in "0123456789abcdef" for c in v):
            return (f"$.rhs.{key} is not a sha256 ({v!r}); a hash that pins "
                    f"nothing is not a fingerprint")
    for key in ("kappa_size", "n_ci_slots", "n_reference_states",
                "ci_fingerprint_size"):
        v = rhs_block.get(key)
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            return f"$.rhs.{key} is not a size ({v!r})"
    return None


def rhs_vectors_contradict_identity(rhs_block, vectors) -> list:
    """Re-derive ``$.rhs`` from the vectors handed in and diff it.

    A precomputed ``rhs_ident=`` is whatever the caller says it is.  The store
    cannot rebuild the RHS itself (the CI slots are block2 MPS objects), but it
    CAN refuse an identity that disagrees with the vectors it was given, which
    is the pair it will compare elementwise on a resume.  Without this, a
    fingerprint of ``+b`` could be declared over the vectors of ``-b``.
    """
    if not isinstance(rhs_block, dict) or not rhs_block:
        return []
    want = {"rhs_kappa": ("kappa_sha256", "kappa_size"),
            "rhs_ci_fingerprint": ("ci_fingerprint_sha256",
                                   "ci_fingerprint_size")}
    out = []
    for name, (sha_key, size_key) in want.items():
        if sha_key not in rhs_block:
            continue
        v = (vectors or {}).get(name)
        if v is None:
            # Not handed over is not a contradiction: with the hashes matching
            # exactly nothing is re-admitted, so the vectors add nothing, and a
            # refusal here would cost a legitimate resume its banked applies.
            # ``_readmit_rebuilt_rhs`` is where a MISSING vector refuses -- when
            # the hashes differ and the difference therefore cannot be measured.
            continue
        v = np.ascontiguousarray(np.asarray(v, dtype=float).ravel())
        got = array_sha256(v)
        if got != rhs_block.get(sha_key):
            out.append(f"$.rhs.{sha_key} says {str(rhs_block.get(sha_key))[:12]} "
                       f"but {name} hashes to {got[:12]}")
        if int(rhs_block.get(size_key, -1)) != int(v.size):
            out.append(f"$.rhs.{size_key} says {rhs_block.get(size_key)!r} but "
                       f"{name} has {v.size}")
    return out

#: Response-object attributes that are pure MECHANICS -- logging, timing, wall
#: budget, tag counters, and derived caches -- and so are excluded from the
#: object identity snapshot.  This is a DENYLIST on purpose: everything else
#: that is a scalar, string, bool or small array is snapshotted, so a NEW knob
#: added to the response object refuses a stale resume by default instead of
#: being silently ignored.  Forgetting an entry here costs a spurious REFUSAL;
#: forgetting an entry in an allowlist would cost a silent ACCEPTANCE.
OBJECT_IDENTITY_DENY = frozenset({
    "_verbose_solver", "_wall_budget_s", "_tag_counter", "_tag_namespace", "_timings", "timing",
    "reference_residual_refinement",
})

#: Attribute-name substrings that mark derived state.  A cache is recomputable
#: from the pinned inputs, and whether it happens to be populated depends on how
#: many solves this process has already run -- pinning it would refuse
#: legitimate resumes without adding information.  ``_eci0_mps_cache`` is the
#: one cache that IS an input, and it is pinned in ``physics``.
OBJECT_IDENTITY_DENY_SUBSTR = ("cache",)

#: Elementwise cap on an array snapshotted into the object identity by hash.
OBJECT_IDENTITY_MAX_ELEMS = 8_000_000


class ResponseRequeueStarvation(RuntimeError):
    """Requeueing cannot help: the last stops banked no new work.

    Distinct from :class:`ResponseDeadlineReached` on purpose.  A deadline stop
    means "requeue me"; this means "a requeue would replay the log, hit the same
    guard, and stop again", i.e. the walltime allotment is smaller than the next
    stage needs.  Raising a different class keeps the requeue wrapper from
    spending the farm's compute on a loop that cannot terminate.
    """


class ResponseDeadlineReached(RuntimeError):
    """The walltime guard stopped the solve at a fresh checkpoint.

    Not an error condition: the checkpoint named by ``checkpoint_path`` is
    complete and a later run resumes from it.  Callers should treat this as
    "requeue me", not "the science failed".
    """

    def __init__(self, message: str, *, checkpoint_path=None, stage=None,
                 iteration=None, applies=None):
        super().__init__(message)
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path else None
        self.stage = stage
        self.iteration = iteration
        self.applies = applies


def is_resumable_stop(exc: BaseException) -> bool:
    """True when ``exc`` is a clean deadline stop with a usable checkpoint."""
    return isinstance(exc, ResponseDeadlineReached)


# --------------------------------------------------------------------- hashing
def array_sha256(a) -> str:
    """Content hash of a float array (C-contiguous float64 bytes)."""
    arr = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
    h = hashlib.sha256()
    h.update(repr(arr.shape).encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def file_sha256(path) -> str:
    p = Path(path)
    if not p.is_file():
        return "MISSING"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def runtime_code_hashes(repo_root=None) -> dict:
    """sha256 of every runtime file that defines the solve, as it is ON DISK.

    Stronger than a commit id: it also catches an uncommitted edit between the
    checkpointing run and the resuming run.
    """
    root = Path(repo_root or REPO_ROOT)
    return {rel: file_sha256(root / rel) for rel in RUNTIME_CODE_PATHS}


def geometry_sha256(mol) -> str:
    """Hash of the geometry as the solve sees it (symbols + Bohr coordinates)."""
    coords = np.asarray(mol.atom_coords(), dtype=np.float64)
    h = hashlib.sha256()
    for i in range(mol.natm):
        h.update(str(mol.atom_symbol(i)).encode())
        h.update(np.ascontiguousarray(coords[i]).tobytes())
    return h.hexdigest()


def _basis_repr(mol) -> str:
    b = getattr(mol, "basis", None)
    if isinstance(b, str):
        return b
    try:
        return json.dumps(b, sort_keys=True, default=str)
    except Exception:                                   # noqa: BLE001
        return repr(b)


# ---------------------------------------------------------------- identity cmp
def _is_num(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)


def identity_mismatches(left: Any, right: Any, *, path: str = "$",
                        float_atol: float = 0.0) -> list:
    """Paths where two identity blocks differ.  Strict by default.

    Discrete fields (str/int/bool/None) must be byte-for-byte equal; floats
    must be bit-for-bit equal unless ``float_atol`` is loosened explicitly.
    Returns human-readable strings naming the field and both values, so a
    refusal can always say WHICH field differed.
    """
    if isinstance(left, dict) and isinstance(right, dict):
        out = []
        only_r = sorted(set(right) - set(left))
        only_l = sorted(set(left) - set(right))
        if only_r:
            out.append(f"{path}: absent in stored checkpoint: {only_r}")
        if only_l:
            out.append(f"{path}: absent in current run: {only_l}")
        for k in sorted(set(left) & set(right)):
            out.extend(identity_mismatches(left[k], right[k],
                                           path=f"{path}.{k}",
                                           float_atol=float_atol))
        return out
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return [f"{path}: length {len(left)} != {len(right)}"]
        out = []
        for i, (a, b) in enumerate(zip(left, right)):
            out.extend(identity_mismatches(a, b, path=f"{path}[{i}]",
                                           float_atol=float_atol))
        return out
    if isinstance(left, bool) or isinstance(right, bool):
        return ([] if (type(left) is type(right) and left == right)
                else [f"{path}: {left!r} != {right!r}"])
    if _is_num(left) and _is_num(right):
        a, b = float(left), float(right)
        if math.isnan(a) and math.isnan(b):
            return []
        if a == b:
            return []
        if float_atol > 0.0 and abs(a - b) <= float_atol:
            return []
        return [f"{path}: {left!r} != {right!r} (delta {a - b:.3e})"]
    if left is None or right is None:
        return [] if left is right else [f"{path}: {left!r} != {right!r}"]
    return ([] if str(left) == str(right)
            else [f"{path}: {left!r} != {right!r}"])


def physics_mismatches(stored: dict, current: dict, *,
                       energy_atol: float = DEFAULT_ENERGY_ATOL,
                       rhs_rtol: float = DEFAULT_RHS_RTOL) -> list:
    """Recomputed-physics agreement, against explicit recorded thresholds.

    A resuming process rebuilds the SA-CASSCF/DMRG reference, which need not be
    bit-identical, so these fields get a threshold instead of exact equality --
    but a mismatch still refuses the resume.
    """
    out = []
    es = stored.get("E_states_active")
    ec = current.get("E_states_active")
    if es is None or ec is None:
        out.append("$.physics.E_states_active: missing on one side")
    elif len(es) != len(ec):
        out.append(f"$.physics.E_states_active: length {len(es)} != {len(ec)}")
    else:
        d = max(abs(float(a) - float(b)) for a, b in zip(es, ec))
        if d > energy_atol:
            out.append(f"$.physics.E_states_active: max |dE| {d:.3e} Eh "
                       f"> energy_atol {energy_atol:.3e}")
    for key in ("b_kappa_norm", "b_norm"):
        a, b = stored.get(key), current.get(key)
        if a is None or b is None:
            continue
        a, b = float(a), float(b)
        denom = max(abs(a), abs(b), 1.0e-300)
        if abs(a - b) / denom > rhs_rtol:
            out.append(f"$.physics.{key}: {a:.12e} vs {b:.12e} "
                       f"(rel {abs(a - b) / denom:.3e} > {rhs_rtol:.3e})")
    return out


def _clamp_tolerances(**kw) -> tuple:
    """Clamp caller tolerances to the contract ceilings.  Tighter only.

    Returns ``(values, clamped)`` where ``clamped`` names every tolerance the
    caller tried to relax and by how much, so the attempt is visible in the
    checkpoint's own record instead of silently honoured.
    """
    caps = {"energy_atol": MAX_ENERGY_ATOL, "rhs_rtol": MAX_RHS_RTOL,
            "replay_rtol": MAX_REPLAY_RTOL, "resid_rtol": MAX_RESID_RTOL}
    out, clamped = {}, {}
    for name, cap in caps.items():
        want = float(kw[name])
        if not math.isfinite(want) or want < 0.0:
            clamped[name] = {"requested": want, "enforced": cap,
                             "reason": "not a finite non-negative number"}
            out[name] = cap
        elif want > cap:
            clamped[name] = {"requested": want, "enforced": cap,
                             "reason": "above the contract ceiling"}
            out[name] = cap
        else:
            out[name] = want
    return out, clamped


def _stored_thresholds_violate_contract(meta: dict) -> list:
    """Re-check AT READ TIME that the thresholds on disk are within contract.

    A checkpoint outlives the process that wrote it.  One written by a build
    whose ceilings were looser than this one's -- or hand-edited to claim they
    were -- is refused, not trusted.
    """
    th = (meta or {}).get("thresholds") or {}
    caps = {"energy_atol": MAX_ENERGY_ATOL, "rhs_rtol": MAX_RHS_RTOL,
            "replay_rtol": MAX_REPLAY_RTOL, "resid_rtol": MAX_RESID_RTOL}
    out = []
    for name, cap in caps.items():
        if name not in th:
            continue
        try:
            got = float(th[name])
        except (TypeError, ValueError):
            out.append(f"$.thresholds.{name}: not a number ({th[name]!r})")
            continue
        if not math.isfinite(got) or got < 0.0 or got > cap:
            out.append(f"$.thresholds.{name}: checkpoint was written with "
                       f"{got:.3e}, above this build's contract ceiling "
                       f"{cap:.3e}")
    return out


def _fp_scalar(v):
    """Canonical, run-stable representation of one object attribute."""
    if isinstance(v, bool) or v is None or isinstance(v, (str,)):
        return v
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    if isinstance(v, np.ndarray):
        if v.size <= OBJECT_IDENTITY_MAX_ELEMS and v.dtype.kind in "fiub":
            return {"sha256": array_sha256(v), "shape": list(v.shape),
                    "dtype": str(v.dtype)}
        return {"type": "ndarray", "shape": list(v.shape),
                "dtype": str(v.dtype)}
    if isinstance(v, (list, tuple)):
        if len(v) <= 64 and all(
                isinstance(x, (bool, str, int, float, np.integer, np.floating))
                or x is None for x in v):
            return [_fp_scalar(x) for x in v]
        if v and all(isinstance(x, np.ndarray) for x in v):
            tot = sum(int(x.size) for x in v)
            if tot <= OBJECT_IDENTITY_MAX_ELEMS:
                flat = np.concatenate([np.asarray(x, dtype=float).ravel()
                                       for x in v])
                return {"sha256": array_sha256(flat),
                        "shapes": [list(x.shape) for x in v]}
        return {"type": type(v).__name__, "len": len(v),
                "elem_types": sorted({type(x).__name__ for x in v})}
    return {"type": type(v).__name__}


def object_identity(obj) -> dict:
    """Snapshot every non-mechanics data attribute of the response object.

    The signature of ``solve_state_sweep_schur`` is not the whole input: the
    response object carries a dozen knobs that change what the solve computes
    and were absent from the identity block -- the outer linear solver
    (``_linear_solver``), the initial guess and its three settings
    (``_initial_guess``, ``_initial_guess_sweeps/_tol/_proj_weight``), the MPS
    fitting accuracy used by every ``_combine_mps`` (``_mps_fit_sweeps``,
    ``_mps_fit_tol``, ``_mps_fit_cutoff``), the stagnation early-exit criteria that decide how many
    iterations run at all (``_stagnation_rtol/_window/_min_iter``), the response
    formulation (``backend``), and the SA phase convention
    (``_phase_ci_list``).  Snapshotting by denylist means a knob added later is
    pinned automatically.
    """
    out: dict = {}
    for name in sorted(dir(obj)):
        if name.startswith("__") or name in OBJECT_IDENTITY_DENY:
            continue
        if any(t in name for t in OBJECT_IDENTITY_DENY_SUBSTR):
            continue
        try:
            v = getattr(obj, name)
        except Exception:                                     # noqa: BLE001
            continue
        if callable(v) or isinstance(v, property):
            continue
        if name == "mc":                # pinned by rotation/geometry/space
            continue
        out[name] = _fp_scalar(v)
    return out


def rhs_fingerprint(obj, rhs) -> tuple:
    """Fingerprint the FULL right-hand side -- BOTH blocks, direction included.

    Returns ``(ident, vectors)``.  ``ident`` goes into the identity block, so
    ``identity_mismatches`` refuses a changed RHS and names ``$.rhs``.
    ``vectors`` are persisted as npz arrays and are what a re-admission (see
    :data:`RHS_VECTOR_RTOL`) compares elementwise.

    WHY THIS EXISTS.  ``solve_state_sweep_schur`` takes an explicit ``rhs=``
    keyword.  It was absent from ``solver_settings`` and therefore from the
    identity block, and the only RHS check was two SCALARS -- ``b_kappa_norm``
    and ``b_norm``.  Negating the RHS leaves both bit-identical, so a resume
    was ACCEPTED, adopted the stored ``rhs_schur`` verbatim, replayed all five
    Schur applies, and returned a kappa with 200% relative error while its own
    inherited residual history said "converged to 3.2e-17".

    The CI block cannot be hashed directly (the slots are block2 MPS objects),
    so it is fingerprinted by overlaps: the Gram matrix of the RHS slots
    ``<c_i|c_j>`` (i<=j) followed by every overlap with the reference SA state
    MPSs ``<c_i|psi_k>``.  The reference overlaps are what make it
    SIGN-sensitive -- the Gram matrix alone is invariant under ``c -> -c``.
    They also make it sensitive to the reference states themselves, so a
    checkpoint cannot be resumed against a differently-converged reference.
    """
    pack = obj.mc.pack_uniq_var
    canon = getattr(obj, "_canonical_kappa", None)
    k = rhs.kappa if hasattr(rhs, "kappa") else rhs[0]
    if canon is not None:
        k = canon(k)
    bk = np.ascontiguousarray(np.asarray(pack(k), dtype=float).ravel())

    ci = list(getattr(rhs, "ci_mps", None) or [])
    fp: list = []
    ovl = getattr(obj, "_mps_overlap", None)
    n_ref = 0
    if ci and ovl is not None:
        for i in range(len(ci)):
            for j in range(i, len(ci)):
                fp.append(float(ovl(ci[i], ci[j])))
        refs = list(getattr(obj, "_state_mps", None) or [])
        n_ref = len(refs)
        for c in ci:
            for r in refs:
                fp.append(float(ovl(c, r)))
    fpv = np.ascontiguousarray(np.asarray(fp, dtype=float).ravel())

    ident = {
        "kind": "packed_orbital_block+ci_overlap_fingerprint/1",
        "kappa_sha256": array_sha256(bk),
        "kappa_size": int(bk.size),
        "n_ci_slots": int(len(ci)),
        "n_reference_states": int(n_ref),
        "ci_fingerprint_sha256": array_sha256(fpv),
        "ci_fingerprint_size": int(fpv.size),
    }
    return ident, {"rhs_kappa": bk, "rhs_ci_fingerprint": fpv}


def build_identity(obj, state: int, *, solver_settings: dict,
                   rhs=None, rhs_ident: Optional[dict] = None,
                   perturbation_id: Optional[str] = None,
                   extra: Optional[dict] = None,
                   for_inspection: bool = False,
                   rhs_vectors_out: Optional[dict] = None,
                   repo_root=None) -> dict:
    """The full identity block a resume must match bit-for-bit.

    ``rhs`` (or a precomputed ``rhs_ident`` from :func:`rhs_fingerprint`) pins
    the right-hand side -- BOTH blocks, direction included.  It is REQUIRED:
    without it a resume cannot tell one perturbation from another at the same
    state, which is how a negated RHS was resumed and returned a 200%-wrong
    kappa.

    ``rhs_ident={}`` USED TO BE ACCEPTED for "a store that will never carry a
    solve".  It is now refused, because it was not the inspector's need and it
    WAS a way back to the original defeat: an empty ``$.rhs`` matches every
    other empty ``$.rhs``, so the structural check, the hash check and the
    elementwise comparison were all skipped and a write of ``+b`` was resumed
    against a run whose right-hand side was ``-b`` (measured relative deviation
    2.000000).  The two needs are now split:

    * READING a checkpoint needs no identity at all -- ``_inspect`` (the CLI)
      opens the npz directly, and ``ResponseCheckpoint(...).load(resume=False)``
      reports without adopting anything.  ``for_inspection=True`` builds an
      identity whose ``$.rhs.kind`` is :data:`RHS_KIND_INSPECTION_ONLY`, which
      :func:`rhs_identity_defect` refuses at both save and resume.
    * SOLVING requires a real fingerprint, derived HERE from the ``rhs`` object
      the caller is about to solve.  A precomputed ``rhs_ident=`` no longer
      stands on its own: it must be accompanied by that ``rhs`` and must equal
      what :func:`rhs_fingerprint` makes of it.  Otherwise the fingerprint is
      whatever the caller says it is, and a stale one resumes a solve against
      another perturbation's Krylov space.
    * ``rhs_vectors_out``, when a dict is passed, is FILLED with the vectors
      from that same single fingerprint call, so the caller can hand
      ``ResponseCheckpoint(rhs_vectors=...)`` the vectors that provably belong
      to the identity without paying for a second fingerprint (measured 1.325 s
      here; 12 new MPS overlaps at production shapes).

    ``perturbation_id`` names WHICH perturbation this solve is (a gradient at
    state s, a NAC pair, a directional FD displacement).  It is pinned, so two
    perturbations that share a checkpoint path refuse each other by name
    instead of one silently adopting the other's Krylov space.
    """
    mc = obj.mc
    mol = mc.mol
    nelec = getattr(obj, "nelec", None)
    if nelec is None:
        nelec = mc.nelecas
    nelec = [int(x) for x in np.atleast_1d(np.asarray(nelec)).ravel()]
    weights = [float(w) for w in np.asarray(obj.weights, dtype=float).ravel()]
    mo = np.asarray(mc.mo_coeff, dtype=float)
    if for_inspection:
        if rhs is not None or rhs_ident is not None:
            raise ValueError(
                "for_inspection=True builds an identity that may never carry "
                "or adopt a solve; do not also pass a right-hand side")
        rhs_block: dict = {"kind": RHS_KIND_INSPECTION_ONLY}
    elif rhs is None:
        raise ValueError(
            "build_identity needs the right-hand side ITSELF: pass rhs=.  "
            "Without it a resume cannot distinguish one perturbation from "
            "another at the same state, which is exactly how a negated RHS was "
            "resumed and returned a kappa with 200% relative error.  A "
            "precomputed rhs_ident= is no longer sufficient on its own: the "
            "fingerprint would be whatever the caller says it is, and a stale "
            "one resumes against another perturbation's Krylov space."
            + (" (rhs_ident= was given without rhs=.)"
               if rhs_ident is not None else ""))
    else:
        # ONE fingerprint call, here, over the object the caller is solving.
        rhs_block, _rhs_vecs = rhs_fingerprint(obj, rhs)
        _defect = rhs_identity_defect(rhs_block)
        if _defect:                                   # pragma: no cover
            raise ValueError(f"rhs_fingerprint produced an unusable $.rhs: "
                             f"{_defect}")
        if rhs_ident is not None:
            # Accepted only as a CROSS-CHECK of a fingerprint the caller
            # already holds -- never as the source of truth.
            differ = sorted(k for k in set(rhs_block) | set(dict(rhs_ident))
                            if dict(rhs_ident).get(k) != rhs_block.get(k))
            if differ:
                raise ValueError(
                    f"build_identity refuses this rhs_ident: it disagrees with "
                    f"the fingerprint of the rhs handed in, on "
                    f"{', '.join(differ)}.  A fingerprint that does not belong "
                    f"to this right-hand side cannot pin it.")
        if rhs_vectors_out is not None:
            rhs_vectors_out.clear()
            rhs_vectors_out.update(_rhs_vecs)
    ident = {
        "format": CHECKPOINT_FORMAT,
        "solver": "sweep_schur",
        "state": int(state),
        "space": {
            "ncas": int(obj.ncas),
            "nelec": nelec,
            "nstates": int(obj.nstates),
            "ncore": int(getattr(mc, "ncore", 0)),
            "nmo": int(mo.shape[1]),
        },
        "rotation": {
            "mo_coeff_sha256": array_sha256(mo),
            "shape": [int(mo.shape[0]), int(mo.shape[1])],
        },
        "geometry": {
            "sha256": geometry_sha256(mol),
            "natm": int(mol.natm),
        },
        "basis": _basis_repr(mol),
        "charge": int(getattr(mol, "charge", 0)),
        "spin": int(getattr(mol, "spin", 0)),
        "weights": weights,
        "weights_sha256": array_sha256(weights),
        "bond_dims": {
            "m_compress": (int(obj._m_compress)
                           if getattr(obj, "_m_compress", None) is not None
                           else None),
            "ci_bra_schedule": _as_list(getattr(obj, "_ci_bra_schedule", None)),
            "ci_noises": _as_list(getattr(obj, "_ci_noises", None)),
        },
        "solver_settings": dict(solver_settings),
        "mps_combine_zero_safe": bool(getattr(obj, "_mps_combine_zero_safe",
                                              True)),
        "runtime_code_sha256": runtime_code_hashes(repo_root),
        # The right-hand side is INSIDE the identity, not beside it -- and
        # resolved above, so there is exactly one place that decides what may
        # count as one.
        "rhs": rhs_block,
        # Everything the response OBJECT carries that changes the answer.
        "solve_object": object_identity(obj),
        "perturbation_id": (None if perturbation_id is None
                            else str(perturbation_id)),
    }
    if extra:
        ident["extra"] = _jsonable(extra)
    return ident


def _as_list(x):
    if x is None:
        return None
    return [float(v) if isinstance(v, float) else int(v)
            if isinstance(v, (int, np.integer)) else float(v) for v in x]


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return {"__array_sha256__": array_sha256(x),
                "shape": [int(s) for s in x.shape]}
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


# ------------------------------------------------------------------ the store
class LoadedCheckpoint:
    """What a matching checkpoint hands back to the solver."""

    def __init__(self, meta: dict, arrays: dict, source: Path,
                 sidecar: Optional[dict] = None):
        self.meta = meta
        self.arrays = arrays
        self.source = Path(source)
        self.sidecar = dict(sidecar or {})

    @property
    def stage(self) -> str:
        return str(self.meta.get("stage", "unknown"))

    @property
    def iteration(self) -> int:
        return int(self.meta.get("iteration", 0))

    @property
    def n_applies(self) -> int:
        return int(self.meta.get("n_applies", 0))

    def array(self, name):
        a = self.arrays.get(name)
        if a is None:
            a = (self.sidecar or {}).get(name)
        if a is None:
            return None
        a = np.asarray(a)
        return None if a.size == 0 and a.ndim == 1 else a

    @property
    def residuals(self) -> dict:
        return {int(k): float(v)
                for k, v in (self.meta.get("residual_history") or [])}

    @property
    def ci_ref(self):
        return self.meta.get("ci_ref")


class ResponseCheckpoint:
    """Atomic, identity-guarded checkpoint store for one state's solve."""

    def __init__(self, path, identity: dict, physics: dict, *,
                 deadline_ts: Optional[float] = None,
                 deadline_margin: float = 1.25,
                 write_reserve_s: float = 120.0,
                 apply_cost_hint_s: Optional[float] = None,
                 replay_rtol: float = MAX_REPLAY_RTOL,
                 resid_rtol: float = MAX_RESID_RTOL,
                 energy_atol: float = MAX_ENERGY_ATOL,
                 rhs_rtol: float = MAX_RHS_RTOL,
                 rhs_vectors: Optional[dict] = None,
                 on_replay_divergence: str = "stop",
                 keep_prev: bool = True,
                 hoo_max_bytes: float = 512.0 * 1024 ** 2,
                 verbose: bool = False):
        self.path = Path(path)
        if self.path.suffix != ".npz":
            self.path = self.path.with_suffix(".npz")
        self.prev_path = self.path.with_name(self.path.name[:-4] + ".prev.npz")
        self.sidecar_path = self.path.with_name(self.path.name[:-4] + ".hoo.npz")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.identity = identity
        self.physics = physics
        self.deadline_ts = (float(deadline_ts) if deadline_ts is not None
                            else None)
        self.deadline_margin = float(deadline_margin)
        self.write_reserve_s = float(write_reserve_s)
        self.apply_cost_hint_s = (float(apply_cost_hint_s)
                                  if apply_cost_hint_s is not None else None)
        # Clamp, do not trust: these are CONTRACT ceilings.  A caller (or a
        # CLI, or an env var, or a config file) can only make them tighter.
        _tol, self.tolerances_clamped = _clamp_tolerances(
            replay_rtol=replay_rtol, resid_rtol=resid_rtol,
            energy_atol=energy_atol, rhs_rtol=rhs_rtol)
        self.replay_rtol = _tol["replay_rtol"]
        self.resid_rtol = _tol["resid_rtol"]
        self.energy_atol = _tol["energy_atol"]
        self.rhs_rtol = _tol["rhs_rtol"]
        if self.tolerances_clamped and verbose:
            print(f"  [ckpt] tolerance request REFUSED and clamped to the "
                  f"contract: {self.tolerances_clamped}", flush=True)
        # The FULL right-hand side of THIS run, for the elementwise comparison
        # that is the only way an $.rhs hash mismatch can be re-admitted.
        self.rhs_vectors = {k: np.ascontiguousarray(
                                np.asarray(v, dtype=float).ravel())
                            for k, v in dict(rhs_vectors or {}).items()}
        if str(on_replay_divergence) not in ("stop", "raise"):
            raise ValueError("on_replay_divergence must be 'stop' or 'raise'")
        self.on_replay_divergence = str(on_replay_divergence)
        self.keep_prev = bool(keep_prev)
        self.hoo_max_bytes = float(hoo_max_bytes)
        self.verbose = bool(verbose)

        # live state
        self._mv_in: list = []
        self._mv_out: list = []
        self._prefix_merged = False
        self._apply_wall: list = []
        self._inherited_apply_wall: list = []
        self._resid: dict = {}
        self._extra_arrays: dict = {}
        self._tail_wall: list = []
        self._sidecar_pending: dict = {}
        self._sidecar_meta: dict = {}
        self._sidecar_loaded: dict = {}
        self._sidecar_skipped: dict = {}
        self._stage = "init"
        self._iteration = 0
        self._n_saves = 0
        self._save_wall = 0.0
        self._save_bytes = 0
        self._ci_ref = None
        self._final = None
        self._t_start = time.time()

        # replay state
        self._replay_in: Optional[np.ndarray] = None
        self._replay_out: Optional[np.ndarray] = None
        self._replay_resid: dict = {}
        self._replay_cursor = 0
        self._replay_active = False
        self._replay_served = 0
        self._replay_vec_dev = 0.0
        self._replay_resid_dev = 0.0
        self._replay_diverged = False
        self._replay_stop_reason = None
        self.resume_report: dict = {"resumed": False, "refused_because": []}
        #: Set when a checkpoint EXISTS at this path, differs ONLY in the
        #: right-hand side, and neither side named its perturbation -- i.e. the
        #: path cannot distinguish two solves.  The caller must fail on this:
        #: recomputing is correct but silently destroys the other solve's
        #: banked applies, on every requeue.
        self.path_collision: Optional[str] = None
        self._resumed_from = None
        self.stopped_by_deadline = False
        # consecutive deadline stops that banked NO new expensive work
        self._inherited_barren = 0

    # ---------------------------------------------------------------- loading
    def _read(self, path: Path):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta_json"].item()))
            arrays = {k: np.array(z[k]) for k in z.files if k != "meta_json"}
        return meta, arrays

    def load(self, *, resume: bool = True) -> Optional[LoadedCheckpoint]:
        """Load and identity-check.  Returns None (and records why) on refusal."""
        reasons: list = []
        if not resume:
            self.resume_report = {"resumed": False,
                                  "refused_because": ["resume disabled by caller"]}
            return None
        # A resume ADOPTS a stored rhs_schur and a stored Krylov space, so an
        # identity that pins no right-hand side may not resume -- whatever it
        # matches.  Checked HERE, at read time, on this run's own identity:
        # build_identity refuses to mint one, and this refuses to act on one
        # that reached the store by any other route (an older build, a
        # hand-built dict, a caller that dropped the key).
        mine_defect = rhs_identity_defect(self.identity.get("rhs"))
        if mine_defect:
            self.resume_report = {
                "resumed": False,
                "refused_because": [f"this run pins no right-hand side: "
                                    f"{mine_defect}"],
                "path": str(self.path),
                "rhs_gate": {"state": "refused", "detail": mine_defect}}
            return None
        mine_bad = rhs_vectors_contradict_identity(self.identity.get("rhs"),
                                                   self.rhs_vectors)
        if mine_bad:
            self.resume_report = {
                "resumed": False,
                "refused_because": ["this run's $.rhs disagrees with the rhs "
                                    "vectors handed to the store: "
                                    + "; ".join(mine_bad)],
                "path": str(self.path),
                "rhs_gate": {"state": "refused",
                             "detail": "; ".join(mine_bad)}}
            return None
        candidates = [p for p in (self.path, self.prev_path) if p.exists()]
        if not candidates:
            self.resume_report = {"resumed": False,
                                  "refused_because": ["no checkpoint on disk"],
                                  "path": str(self.path)}
            return None
        for p in candidates:
            try:
                meta, arrays = self._read(p)
            except Exception as exc:                      # noqa: BLE001
                reasons.append(f"{p.name}: unreadable ({type(exc).__name__}: {exc})")
                continue
            # READ-TIME re-check of the contract itself.  The checkpoint on
            # disk outlives the process that wrote it, so what it CLAIMS it was
            # allowed to tolerate is checked against this build's ceilings.
            bad_th = _stored_thresholds_violate_contract(meta)
            if bad_th:
                reasons.append(f"{p.name}: refuses the contract -> "
                               + "; ".join(bad_th))
                continue
            # Integrity of the arrays themselves.  rhs_schur, the Krylov log
            # and the orbital iterate are ADOPTED verbatim on resume, so a
            # hand-edited npz would put someone else's numbers straight into
            # this solve.  Recorded at write time, verified here.
            bad_arr = [f"{k}: sha256 {array_sha256(arrays[k])[:12]} != recorded "
                       f"{v[:12]}"
                       for k, v in sorted((meta.get("array_sha256")
                                           or {}).items())
                       if k in arrays and array_sha256(arrays[k]) != v]
            if bad_arr:
                reasons.append(f"{p.name}: array tampered -> "
                               + "; ".join(bad_arr))
                continue
            # ...and re-judge the RECORDED one the same way.  A checkpoint
            # written before the RHS lived inside the identity, or edited to
            # drop it, must not be matched against anything -- least of all
            # against another empty block.
            stored_defect = rhs_identity_defect(
                (meta.get("identity") or {}).get("rhs"))
            if stored_defect:
                reasons.append(f"{p.name}: pins no right-hand side -> "
                               f"{stored_defect}")
                continue
            mism = identity_mismatches(self.identity, meta.get("identity", {}))
            mism, rhs_note = self._readmit_rebuilt_rhs(mism, meta, arrays)
            mism += physics_mismatches(meta.get("physics", {}), self.physics,
                                       energy_atol=self.energy_atol,
                                       rhs_rtol=self.rhs_rtol)
            if mism:
                reasons.append(f"{p.name}: identity mismatch -> " + "; ".join(mism[:12]))
                continue
            side = self._read_sidecar(meta)
            loaded = LoadedCheckpoint(meta, arrays, p, sidecar=side)
            self._sidecar_loaded = dict.fromkeys(sorted(side), True)
            self._sidecar_meta = dict((meta.get("sidecar") or {}).get("arrays")
                                      or {})
            self._sidecar_skipped = dict(
                (meta.get("sidecar") or {}).get("skipped") or {})
            self._adopt(loaded)
            self.resume_report = {
                "resumed": True,
                "source": str(p),
                "stage": loaded.stage,
                "iteration": loaded.iteration,
                "n_applies": loaded.n_applies,
                "written_at": meta.get("written_at"),
                "written_by": meta.get("written_by"),
                "refused_because": reasons,
                "rhs_gate": rhs_note,
                "tolerances_clamped": dict(self.tolerances_clamped),
            }
            return loaded
        self.resume_report = {"resumed": False, "refused_because": reasons,
                              "path": str(self.path),
                              "tolerances_clamped": dict(self.tolerances_clamped)}
        return None

    # -------------------------------------------------------------- rhs gate
    def _readmit_rebuilt_rhs(self, mism: list, meta: dict, arrays: dict):
        """The ONLY way an ``$.rhs`` hash mismatch can be re-admitted.

        A resuming process rebuilds the SA-CASSCF/DMRG reference and therefore
        rebuilds the RHS, which need not be bit-identical -- so a strict hash
        alone would refuse every legitimate resume.  When the ONLY identity
        mismatches are inside ``$.rhs``, and only then, the FULL stored RHS
        vectors (both blocks) are compared elementwise with the fixed module
        constant :data:`RHS_VECTOR_RTOL`.  This is direction-sensitive, which
        two scalar norms were not: the negated RHS that used to resume scores
        exactly 2.0 here.

        The constant is not a kwarg, not an env var and not reachable from any
        config: it cannot be relaxed by a caller.  Any mismatch OUTSIDE
        ``$.rhs`` refuses immediately, unexamined.
        """
        if not mism:
            return mism, {"state": "exact", "detail": "rhs hashes matched"}
        rhs_only = [m for m in mism if m.startswith("$.rhs")]
        if len(rhs_only) != len(mism):
            return mism, {"state": "not_reached",
                          "detail": "refused on a non-rhs identity field"}
        stored_rhs = ((meta.get("identity") or {}).get("rhs") or {})
        mine = (self.identity.get("rhs") or {})
        # Structural facts are NEVER re-admitted: a different number of CI
        # slots, a different orbital dimension or a different fingerprint kind
        # is a different problem, not a rebuilt reference.
        for key in ("kind", "kappa_size", "n_ci_slots", "n_reference_states",
                    "ci_fingerprint_size"):
            if stored_rhs.get(key) != mine.get(key):
                return mism, {
                    "state": "refused",
                    "detail": (f"$.rhs.{key} is structural and is never "
                               f"re-admitted: {stored_rhs.get(key)!r} != "
                               f"{mine.get(key)!r}")}
        devs = {}
        for name in ("rhs_kappa", "rhs_ci_fingerprint"):
            cur = self.rhs_vectors.get(name)
            old = arrays.get(name)
            if cur is None or old is None:
                return mism, {
                    "state": "refused",
                    "detail": (f"$.rhs hash differs and {name} is not "
                               f"available on both sides, so the difference "
                               f"cannot be measured -- refusing")}
            old = np.asarray(old, dtype=float).ravel()
            if old.shape != cur.shape:
                return mism, {"state": "refused",
                              "detail": (f"{name}: shape {old.shape} != "
                                         f"{cur.shape}")}
            if cur.size == 0:
                devs[name] = 0.0
                continue
            denom = max(float(np.linalg.norm(old)),
                        float(np.linalg.norm(cur)), 1.0e-300)
            devs[name] = float(np.linalg.norm(cur - old) / denom)
        worst = max(devs.values()) if devs else 0.0
        if worst > RHS_VECTOR_RTOL:
            named = ", ".join(f"{k} rel dev {v:.6e}" for k, v in devs.items())
            if (self.identity.get("perturbation_id") is None
                    and (meta.get("identity") or {}).get("perturbation_id")
                    is None):
                self.path_collision = (
                    f"stored $.rhs.kappa_sha256="
                    f"{stored_rhs.get('kappa_sha256', '?')[:16]} vs this run's "
                    f"{mine.get('kappa_sha256', '?')[:16]} ({named}); "
                    f"perturbation_id is None on both sides")
            return (mism + [f"$.rhs: the right-hand side is NOT the one this "
                            f"checkpoint was written for ({named}; ceiling "
                            f"{RHS_VECTOR_RTOL:.3e}).  A resume would adopt "
                            f"the stored rhs_schur and the stored Krylov "
                            f"space, i.e. solve the OTHER problem."],
                    {"state": "refused", "deviations": devs,
                     "ceiling": RHS_VECTOR_RTOL})
        return [], {"state": "readmitted_within_ceiling", "deviations": devs,
                    "ceiling": RHS_VECTOR_RTOL}

    def _adopt(self, loaded: LoadedCheckpoint):
        """Carry a matching checkpoint's history forward into this run."""
        mv_in = loaded.array("mv_in")
        mv_out = loaded.array("mv_out")
        if mv_in is not None and mv_out is not None and mv_in.shape[0] > 0:
            self._replay_in = np.atleast_2d(np.asarray(mv_in, dtype=float))
            self._replay_out = np.atleast_2d(np.asarray(mv_out, dtype=float))
            self._replay_active = True
        self._replay_resid = loaded.residuals
        self._resid = dict(self._replay_resid)
        self._iteration = loaded.iteration
        self._stage = loaded.stage
        self._ci_ref = loaded.ci_ref
        self._resumed_from = {
            "source": str(loaded.source),
            "stage": loaded.stage,
            "iteration": loaded.iteration,
            "n_applies": loaded.n_applies,
            "written_at": loaded.meta.get("written_at"),
            "chain": loaded.meta.get("resumed_from"),
        }
        self._inherited_barren = int(loaded.meta.get("barren_stops", 0) or 0)
        aw = loaded.array("apply_wall_s")
        self._inherited_apply_wall = ([float(v) for v in np.asarray(aw).ravel()]
                                      if aw is not None else [])

    # ----------------------------------------------------------------- replay
    def replay_lookup(self, x) -> Optional[np.ndarray]:
        """Serve one logged Schur apply, or None (and end the replay)."""
        if not self._replay_active:
            return None
        if self._replay_cursor >= self._replay_in.shape[0]:
            self._replay_active = False
            self._replay_stop_reason = "log exhausted"
            return None
        xs = self._replay_in[self._replay_cursor]
        xq = np.asarray(x, dtype=float).ravel()
        if xq.shape != xs.shape:
            self._replay_active = False
            self._replay_stop_reason = (f"vector shape {xq.shape} != logged "
                                        f"{xs.shape}")
            return None
        denom = max(float(np.linalg.norm(xs)), 1.0e-300)
        dev = float(np.linalg.norm(xq - xs)) / denom
        if dev > self.replay_rtol:
            self._replay_active = False
            self._replay_stop_reason = (f"apply #{self._replay_cursor + 1} input "
                                        f"deviates {dev:.3e} > replay_rtol "
                                        f"{self.replay_rtol:.3e}")
            return None
        self._replay_vec_dev = max(self._replay_vec_dev, dev)
        y = np.array(self._replay_out[self._replay_cursor], dtype=float)
        self._replay_cursor += 1
        self._replay_served += 1
        return y

    @property
    def n_replayed(self) -> int:
        return self._replay_served

    # ---------------------------------------------------------------- recording
    def _merge_replayed_prefix(self):
        """Carry the successfully replayed prefix into this run's own log.

        The replay is strictly in order and stops for good at the first miss,
        so the prefix length is final by the time the first fresh apply lands.
        """
        if self._prefix_merged:
            return
        self._prefix_merged = True
        if self._replay_in is None or self._replay_cursor <= 0:
            return
        self._mv_in = [np.array(v) for v in self._replay_in[:self._replay_cursor]]
        self._mv_out = [np.array(v) for v in self._replay_out[:self._replay_cursor]]

    def _log_arrays(self):
        """(mv_in, mv_out) as lists, whether or not a fresh apply has landed."""
        if self._prefix_merged or not (self._replay_in is not None
                                       and self._replay_cursor > 0):
            return self._mv_in, self._mv_out
        return ([np.array(v) for v in self._replay_in[:self._replay_cursor]],
                [np.array(v) for v in self._replay_out[:self._replay_cursor]])

    def record_apply(self, x, y, wall_s: float):
        self._merge_replayed_prefix()
        self._mv_in.append(np.asarray(x, dtype=float).ravel())
        self._mv_out.append(np.asarray(y, dtype=float).ravel())
        self._apply_wall.append(float(wall_s))

    def record_residual(self, iteration: int, value: float):
        """Record a GMRES residual; verify it against the replayed original."""
        it = int(iteration)
        val = float(value)
        old = self._replay_resid.get(it)
        if old is not None:
            denom = max(abs(old), 1.0e-300)
            dev = abs(val - old) / denom
            self._replay_resid_dev = max(self._replay_resid_dev, dev)
            if dev > self.resid_rtol:
                self._replay_diverged = True
                self._replay_active = False
                msg = (f"resumed iteration {it} residual {val:.6e} deviates "
                       f"{dev:.3e} from the checkpointed {old:.6e} "
                       f"(resid_rtol {self.resid_rtol:.3e})")
                self._replay_stop_reason = msg
                if self.on_replay_divergence == "raise":
                    raise RuntimeError("checkpoint replay diverged: " + msg)
        self._resid[it] = val
        self._iteration = max(self._iteration, it)

    def set_sidecar_array(self, name: str, value):
        """Queue a large WRITE-ONCE array for the sidecar file.

        Written at most once per store (it never changes during a solve), and
        only if it fits under ``hoo_max_bytes``.  Refusing to write it is
        recorded, never silent.
        """
        if value is None:
            self._sidecar_pending.pop(name, None)
            return
        arr = np.ascontiguousarray(np.asarray(value, dtype=float))
        if name in self._sidecar_meta or name in self._sidecar_skipped:
            return                                  # already decided
        if arr.nbytes > self.hoo_max_bytes:
            self._sidecar_skipped[name] = {
                "nbytes": int(arr.nbytes),
                "hoo_max_bytes": float(self.hoo_max_bytes),
                "reason": "over hoo_max_bytes; recomputed on resume "
                          "(replay_rtol absorbs the 1e-15 rebuild noise)",
            }
            if self.verbose:
                print(f"  [ckpt] sidecar {name} SKIPPED "
                      f"({arr.nbytes / 1e9:.2f} GB > "
                      f"{self.hoo_max_bytes / 1e9:.2f} GB)", flush=True)
            return
        self._sidecar_pending[name] = arr

    def _write_sidecar(self):
        """Atomically write the pending write-once arrays; record their hashes."""
        if not self._sidecar_pending:
            return 0.0
        t0 = time.perf_counter()
        arrays = dict(self._sidecar_pending)
        if self.sidecar_path.exists():
            try:
                with np.load(self.sidecar_path, allow_pickle=False) as z:
                    for k in z.files:
                        if k not in arrays:
                            arrays[k] = np.array(z[k])
            except Exception:                            # noqa: BLE001
                pass
        tmp = self.sidecar_path.with_name(
            f"{self.sidecar_path.name}.tmp.{os.getpid()}.npz")
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.sidecar_path)
        for k, v in self._sidecar_pending.items():
            self._sidecar_meta[k] = {"sha256": array_sha256(v),
                                     "shape": [int(x) for x in v.shape],
                                     "nbytes": int(v.nbytes)}
        self._sidecar_pending = {}
        dt = time.perf_counter() - t0
        if self.verbose:
            print(f"  [ckpt] sidecar written {self.sidecar_path.name} "
                  f"{self.sidecar_path.stat().st_size / 1e6:.1f} MB "
                  f"{dt:.2f} s", flush=True)
        return dt

    def _read_sidecar(self, meta: dict) -> dict:
        """Load sidecar arrays whose recorded sha256 still matches.  Fail-closed."""
        rec = (meta.get("sidecar") or {}).get("arrays") or {}
        if not rec or not self.sidecar_path.exists():
            return {}
        out = {}
        try:
            with np.load(self.sidecar_path, allow_pickle=False) as z:
                for name, info in rec.items():
                    if name not in z.files:
                        continue
                    a = np.array(z[name])
                    if array_sha256(a) != info.get("sha256"):
                        continue                     # tampered / stale: drop it
                    out[name] = a
        except Exception:                                # noqa: BLE001
            return {}
        return out

    def record_tail_work(self, stage: str, wall_s: float):
        """Register that an expensive TAIL stage was actually paid here."""
        self._tail_wall.append((str(stage), float(wall_s)))

    def set_extra_array(self, name: str, value):
        if value is None:
            self._extra_arrays.pop(name, None)
        else:
            self._extra_arrays[name] = np.ascontiguousarray(
                np.asarray(value, dtype=float))

    def set_ci_ref(self, ref):
        self._ci_ref = ref

    def set_final(self, d):
        self._final = _jsonable(d)

    # -------------------------------------------------------------- deadline
    def expected_apply_cost_s(self) -> float:
        # the MAX observed cost (this run's, else the checkpointed run's) --
        # a mean would under-reserve on the expensive iteration
        observed = list(self._apply_wall) + list(self._inherited_apply_wall)
        if observed:
            return float(max(observed))
        if self.apply_cost_hint_s is not None:
            return float(self.apply_cost_hint_s)
        return 0.0

    def time_left_s(self) -> Optional[float]:
        if self.deadline_ts is None:
            return None
        return float(self.deadline_ts - time.time())

    def computed_anything_here(self) -> bool:
        """True if THIS process paid for at least one expensive step."""
        return bool(self._apply_wall) or bool(self._tail_wall)

    def barren_stops(self) -> int:
        """Consecutive deadline stops that banked no new expensive work."""
        if self.computed_anything_here():
            return 0
        return self._inherited_barren + (1 if self.stopped_by_deadline else 0)

    def would_starve(self, limit: int = 2) -> bool:
        """True when stopping again would just repeat a no-progress cycle."""
        return (not self.computed_anything_here()
                and self._inherited_barren >= int(limit))

    def starvation_message(self, stage: str, *, next_cost_s=None) -> str:
        est = (float(next_cost_s) if next_cost_s is not None
               else self.expected_apply_cost_s())
        return (f"requeueing cannot help: {self._inherited_barren} consecutive "
                f"stop(s) banked no new work and this run computed nothing "
                f"before hitting the guard at stage '{stage}', which needs "
                f"~{est:.0f}s. The walltime allotment is smaller than this "
                f"stage, so a requeue would replay the log and stop here "
                f"again. Ask for more walltime (or lower the cost of this "
                f"stage) instead of resubmitting.")

    def should_stop(self, *, next_cost_s: Optional[float] = None) -> bool:
        """True when the next expensive step would not finish before the wall."""
        if self.deadline_ts is None:
            return False
        est = (float(next_cost_s) if next_cost_s is not None
               else self.expected_apply_cost_s())
        need = self.deadline_margin * est + self.write_reserve_s
        return (time.time() + need) >= self.deadline_ts

    def stop_message(self, *, next_cost_s: Optional[float] = None) -> str:
        est = (float(next_cost_s) if next_cost_s is not None
               else self.expected_apply_cost_s())
        left = self.time_left_s()
        return (f"walltime guard: {left:.0f}s left, next step needs "
                f"~{self.deadline_margin * est + self.write_reserve_s:.0f}s "
                f"(est {est:.0f}s x margin {self.deadline_margin} + reserve "
                f"{self.write_reserve_s:.0f}s); stopping at a fresh checkpoint")

    # ------------------------------------------------------------------ saving
    def save(self, *, stage: Optional[str] = None,
             kappa=None, iteration: Optional[int] = None) -> float:
        """Atomically persist the current state.  Returns the write wall time."""
        # Banking applies under an identity that no resume may adopt is a silent
        # waste of the whole compute window, so it fails loudly at the first
        # save instead of at the requeue that needed it.
        _defect = rhs_identity_defect(self.identity.get("rhs"))
        if _defect:
            raise ValueError(
                f"refusing to bank a checkpoint under an identity that pins no "
                f"right-hand side: {_defect}.  Nothing could ever resume it.")
        t0 = time.perf_counter()
        if stage is not None:
            self._stage = str(stage)
        if iteration is not None:
            self._iteration = int(iteration)
        arrays: dict = {}
        n_orb = None
        if kappa is not None:
            arrays["kappa"] = np.ascontiguousarray(
                np.asarray(kappa, dtype=float).ravel())
            n_orb = int(arrays["kappa"].size)
        mv_in, mv_out = self._log_arrays()
        if mv_in:
            arrays["mv_in"] = np.ascontiguousarray(np.vstack(mv_in))
            arrays["mv_out"] = np.ascontiguousarray(np.vstack(mv_out))
            n_orb = n_orb or int(arrays["mv_in"].shape[1])
        all_wall = list(self._inherited_apply_wall[:self._replay_cursor]) \
            + list(self._apply_wall)
        if all_wall:
            arrays["apply_wall_s"] = np.asarray(all_wall, dtype=float)
        for k, v in self._extra_arrays.items():
            arrays[k] = v
        # The FULL right-hand side rides in every generation, so a later reader
        # can MEASURE how far a rebuilt RHS is from the one this Krylov space
        # belongs to instead of comparing two scalar norms.  Written from the
        # store's own state so a caller cannot forget to.
        for k, v in self.rhs_vectors.items():
            arrays.setdefault(k, v)
        sidecar_wall = self._write_sidecar()
        meta = {
            "format": CHECKPOINT_FORMAT,
            "stage": self._stage,
            "iteration": int(self._iteration),
            "n_applies": int(len(mv_in)),
            "n_applies_computed_here": int(len(self._apply_wall)),
            "orb_dim": n_orb,
            "residual_history": [[int(k), float(v)]
                                 for k, v in sorted(self._resid.items())],
            "identity": self.identity,
            "physics": self.physics,
            "thresholds": {
                "energy_atol": self.energy_atol,
                "rhs_rtol": self.rhs_rtol,
                "replay_rtol": self.replay_rtol,
                "resid_rtol": self.resid_rtol,
                "on_replay_divergence": self.on_replay_divergence,
                # the ceilings this build enforces, and any relaxation a caller
                # asked for and did NOT get
                "contract_ceilings": {
                    "energy_atol": MAX_ENERGY_ATOL,
                    "rhs_rtol": MAX_RHS_RTOL,
                    "replay_rtol": MAX_REPLAY_RTOL,
                    "resid_rtol": MAX_RESID_RTOL,
                    "rhs_vector_rtol": RHS_VECTOR_RTOL,
                },
                "clamped_from_caller": dict(self.tolerances_clamped),
            },
            "deadline_ts": self.deadline_ts,
            "deadline_margin": self.deadline_margin,
            "write_reserve_s": self.write_reserve_s,
            "written_at": time.time(),
            "written_at_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "written_by": {
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "slurm_job": os.environ.get("SLURM_JOB_ID"),
                "wall_since_process_start_s": time.time() - self._t_start,
            },
            "array_sha256": {k: array_sha256(v) for k, v in arrays.items()},
            "resumed_from": self._resumed_from,
            "barren_stops": int(self.barren_stops()),
            "computed_anything_here": bool(self.computed_anything_here()),
            "sidecar": {
                "file": (self.sidecar_path.name if self._sidecar_meta else None),
                "arrays": dict(self._sidecar_meta),
                "skipped": dict(self._sidecar_skipped),
                "hoo_max_bytes": float(self.hoo_max_bytes),
                "reloaded": sorted(self._sidecar_loaded),
                "write_wall_s": float(sidecar_wall),
            },
            "replay": self.replay_stats(),
            "ci_ref": _jsonable(self._ci_ref) if self._ci_ref else None,
            "final": self._final,
            "n_saves_this_process": int(self._n_saves) + 1,
        }
        tmp = self.path.with_name(f"{self.path.name}.tmp.{os.getpid()}.npz")
        with open(tmp, "wb") as f:
            np.savez(f, meta_json=np.array(json.dumps(meta)), **arrays)
            f.flush()
            os.fsync(f.fileno())
        nbytes = tmp.stat().st_size
        if self.keep_prev and self.path.exists():
            os.replace(self.path, self.prev_path)
        os.replace(tmp, self.path)
        try:
            dfd = os.open(str(self.path.parent), os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except OSError:
            pass
        dt = time.perf_counter() - t0
        self._n_saves += 1
        self._save_wall += dt
        self._save_bytes = int(nbytes)
        if self.verbose:
            print(f"  [ckpt] stage={self._stage} iter={self._iteration} "
                  f"applies={meta['n_applies']} {nbytes / 1e6:.2f} MB "
                  f"{dt * 1e3:.1f} ms -> {self.path.name}", flush=True)
        return dt

    # ------------------------------------------------------------------ report
    def replay_stats(self) -> dict:
        return {
            "active": bool(self._replay_active),
            "served": int(self._replay_served),
            "available": (int(self._replay_in.shape[0])
                          if self._replay_in is not None else 0),
            "max_input_deviation": float(self._replay_vec_dev),
            "max_residual_deviation": float(self._replay_resid_dev),
            "diverged": bool(self._replay_diverged),
            "stop_reason": self._replay_stop_reason,
        }

    def report(self) -> dict:
        return {
            "path": str(self.path),
            "stage": self._stage,
            "iteration": int(self._iteration),
            "n_saves": int(self._n_saves),
            "save_wall_total_s": float(self._save_wall),
            "save_wall_mean_s": (float(self._save_wall / self._n_saves)
                                 if self._n_saves else None),
            "last_size_bytes": int(self._save_bytes),
            "applies_computed": int(len(self._mv_in)),
            "tail_work_computed": [[s, w] for s, w in self._tail_wall],
            "barren_stops": int(self.barren_stops()),
            "applies_replayed": int(self._replay_served),
            "apply_wall_mean_s": (float(np.mean(self._apply_wall))
                                  if self._apply_wall else None),
            "resume": dict(self.resume_report),
            "replay": self.replay_stats(),
            "tolerances_clamped": dict(self.tolerances_clamped),
            "deadline_ts": self.deadline_ts,
            "stopped_by_deadline": bool(self.stopped_by_deadline),
            "sidecar": {"written": sorted(self._sidecar_meta),
                        "reloaded": sorted(self._sidecar_loaded),
                        "skipped": dict(self._sidecar_skipped)},
            "residual_history": [[int(k), float(v)]
                                 for k, v in sorted(self._resid.items())],
        }


# ------------------------------------------------------------------ CI slots
def persist_ci_mps(obj, ci_list, *, tag_prefix: str) -> Optional[dict]:
    """Copy the CI response slots to stable block2 tags in the driver scratch.

    Returns a reference dict (scratch dir + per-slot tags) or None if block2
    refuses; None simply means a resume recomputes the final CI solve.
    """
    if ci_list is None:
        return None
    try:
        scratch = str(getattr(obj._driver_su2, "scratch", "") or "")
        tags = []
        for i, m in enumerate(ci_list):
            tag = f"{tag_prefix}-ZC{i}"
            obj._copy_mps(m, tag=tag)
            tags.append(tag)
        return {"kind": "block2_tags", "scratch": scratch, "tags": tags,
                "nstates": int(len(tags))}
    except Exception as exc:                             # noqa: BLE001
        return {"kind": "failed", "error": f"{type(exc).__name__}: {exc}"}


def load_ci_mps(obj, ref) -> Optional[list]:
    """Reload CI slots from a checkpoint reference, or None if unavailable."""
    if not ref or ref.get("kind") != "block2_tags":
        return None
    scratch = str(getattr(obj._driver_su2, "scratch", "") or "")
    if os.path.realpath(scratch) != os.path.realpath(str(ref.get("scratch", ""))):
        return None
    try:
        out = []
        with obj._use_su2_frame():
            for tag in ref["tags"]:
                out.append(obj._driver_su2.load_mps(tag))
        return out
    except Exception:                                    # noqa: BLE001
        return None


# ---------------------------------------------------------------------- CLI
def _inspect(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"].item()))
        shapes = {k: list(np.asarray(z[k]).shape) for k in z.files
                  if k != "meta_json"}
    print(json.dumps({"file": str(path), "arrays": shapes, "meta": meta},
                     indent=1, sort_keys=True))
    return 0


def main(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) >= 2 and argv[0] == "inspect":
        return _inspect(argv[1])
    print(__doc__)
    print("usage: python response_checkpoint.py inspect <checkpoint.npz>")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
