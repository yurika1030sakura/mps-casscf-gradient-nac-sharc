"""Use the solver's fresh initial certificate to validate an archived guess.

No stored scalar is accepted as a current residual. Structural checks and the
original same-contract requirement remain unchanged. The returned callback
must run on the solver's initial progress event, before preconditioning or a
new direction; it checks the newly computed certificate using the original
restart identity tolerances. Final and independent cold checks are unaffected.
"""
from pathlib import Path
import json
import numpy as np

from response_restart import read_response_archive_for_recertification, ResponseArchiveMismatch
from response_contract import require_same_contract, operator_contract


def prepare_deferred_response_guess(obj, response_dir, scratch_dir, *,
                                    restoration, quantity, state, which='final',
                                    diagnostic_path=None):
    """Return (unqualified trial, metadata, mandatory initial-progress check).

    This API is an opt-in orchestration optimization. Callers must chain the
    returned check before all existing progress actions; the unchanged solver
    always publishes a freshly measured initial certificate before any solve.
    """
    if quantity not in {'gradient', 'nac'} or (quantity == 'nac' and state != 0):
        raise ValueError('Deferred archive loader supports state gradients or the existing 0/1 NAC protocol')
    trial, info = read_response_archive_for_recertification(
        obj, response_dir, scratch_dir, restoration=restoration,
        quantity=quantity, state=state, which=which)
    stored = info['stored_certificate']
    require_same_contract(obj, stored)
    contract = operator_contract(obj)
    info.update(fresh_reapplication=None, numerically_accepted=False,
                requires_fresh_initial_solver_certificate=True,
                initial_certificate_owner='solver_initial_measurement',
                duplicate_pre_solver_matvec_performed=False)
    validated = False

    def check_initial(progress_record, current_vector):
        nonlocal validated
        if validated:
            return
        if progress_record.get('iterations') != 0 or current_vector is not trial:
            raise RuntimeError('Deferred restart must validate the exact trial at initial progress')
        if (progress_record.get('rhs_kind') != ('nac' if quantity == 'nac' else 'grad')
                or progress_record.get('state') != state
                or progress_record.get('nac_pair') != ([0, 1] if quantity == 'nac' else None)):
            raise ValueError('Solver perturbation differs from the archived guess')
        fresh = progress_record.get('current_certificate')
        if not isinstance(fresh, dict):
            raise RuntimeError('Missing fresh initial response certificate')
        if (fresh.get('state') != state
                or fresh.get('extra', {}).get('operator_contract') != contract
                or operator_contract(obj) != contract
                or fresh.get('residual_tol') != stored.get('residual_tol')):
            raise ValueError('Fresh initial certificate has a different response contract')
        old_rel = float(stored['true_residual_relative'])
        new_rel = float(fresh['true_residual_relative'])
        evidence = {'source': str(response_dir), 'which': which,
                    'response_archive_sha256': info['response_archive_sha256'],
                    'stored_certificate': stored, 'fresh_certificate': fresh,
                    'absolute_residual_difference': float(abs(new_rel-old_rel)),
                    'matching_rtol': 1e-3, 'matching_atol': 1e-9,
                    'measurement_owner': 'solver_initial_measurement',
                    'diagnostic_only': True, 'derivatives_released': False}
        if diagnostic_path is not None:
            from adaptive_response import _finite_diagnostic
            Path(diagnostic_path).write_text(
                json.dumps(_finite_diagnostic(evidence), indent=2, allow_nan=False) + '\n')
        if (not np.isfinite([old_rel, new_rel]).all()
                or not np.isclose(old_rel, new_rel, rtol=1e-3, atol=1e-9)):
            raise ResponseArchiveMismatch(evidence, trial)
        leakage = fresh.get('root_projector_leakage')
        if leakage is None or not np.isfinite(leakage) or leakage >= 1e-6:
            raise ValueError('Initial trial fails the unchanged root-leakage gate')
        validated = True
        info.update(fresh_reapplication=fresh, numerically_accepted=True,
                    requires_fresh_initial_solver_certificate=False,
                    meaning='Fresh initial identity checked; this is not response convergence or derivative acceptance.')

    return trial, info, check_initial
