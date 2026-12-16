"""Check the stored electronic reference without silently solving another one."""
from __future__ import annotations
import numpy as np
import uuid


def validate_stored_mps_layout(roots, *, expected_sites=None, expected_target=None):
    """Reject incompatible layouts before any native tensor contraction."""
    roots = list(roots)
    if not roots:
        raise ValueError('Stored MPS roots are required for the overlap check')
    for root in roots:
        if expected_sites is not None and getattr(root, 'n_sites', None) != expected_sites:
            raise ValueError('Stored-reference MPS site count does not match the active space')
        if expected_target is not None and getattr(getattr(root, 'info', None), 'target', None) != expected_target:
            raise ValueError('Stored-reference MPS quantum sector does not match the driver')
    return roots


def certify_stored_mps_roots(driver, roots, *, norm_tol=1e-8, orthogonality_tol=1e-6,
                             expected_sites=None, expected_target=None):
    """Check norms and mutual overlaps without optimizing or changing the roots.

    Unit norms alone do not make a multistate reference orthogonal. Contract
    every ordered overlap on independent copies: native expectation routines
    can move their input MPS centers. This is an overlap certificate only,
    not a test of eigenstate, orbital, or response convergence.
    """
    if not np.isfinite([norm_tol, orthogonality_tol]).all() or min(norm_tol, orthogonality_tol) <= 0:
        raise ValueError('Positive finite reference overlap tolerances are required')
    roots = validate_stored_mps_layout(roots, expected_sites=expected_sites,
                                      expected_target=expected_target)
    identity = driver.get_identity_mpo()
    prefix = 'REFGRAM-' + uuid.uuid4().hex[:12]
    gram = np.asarray([
        [driver.expectation(
            driver.copy_mps(a, f'{prefix}-{i}-{j}-B'), identity,
            driver.copy_mps(b, f'{prefix}-{i}-{j}-K'), iprint=0)
         for j, b in enumerate(roots)]
        for i, a in enumerate(roots)
    ])
    if not np.isfinite(gram).all():
        raise ValueError('Stored-reference root Gram matrix is nonfinite')
    hermiticity_error = float(np.max(np.abs(gram - gram.conj().T)))
    if hermiticity_error > norm_tol:
        raise ValueError('Stored-reference root Gram matrix is not Hermitian')
    diagonal = np.diag(gram)
    norm_error = float(np.max(np.abs(diagonal - 1)))
    if norm_error > norm_tol or np.any(diagonal.real <= 0):
        raise ValueError('Stored-reference MPS norms failed')
    normalized = gram / np.sqrt(diagonal.real[:, None] * diagonal.real[None, :])
    orthogonality_error = float(np.max(np.abs(normalized - np.eye(len(roots)))))
    if orthogonality_error > orthogonality_tol:
        raise ValueError(
            f'Stored-reference root orthogonality failed: '
            f'{orthogonality_error:.6e} exceeds {orthogonality_tol:.6e}')
    return {'gram': gram, 'norms': diagonal.real,
            'normalized_gram': normalized,
            'norm_error': norm_error, 'hermiticity_error': hermiticity_error,
            'orthogonality_error': orthogonality_error,
            'norm_tolerance': float(norm_tol),
            'orthogonality_tolerance': float(orthogonality_tol)}


def stored_reference_orbital_gradient(mc):
    """Evaluate the orbital gradient of ``mc.ci`` at ``mc.mo_coeff``.

    PySCF's zero-argument ``get_grad`` runs CASCI. Supplying the stored-state
    RDMs avoids changing MPS roots, energies, or state identity during a check.
    """
    if mc.ci is None:
        raise ValueError('Stored electronic states are required for stationarity')
    dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, mc.ncas, mc.nelecas)
    gradient = np.asarray(mc.get_grad(casdm1_casdm2=(dm1, dm2)), dtype=float)
    if not np.isfinite(gradient).all():
        raise ValueError('Stored-reference orbital gradient is nonfinite')
    return gradient
