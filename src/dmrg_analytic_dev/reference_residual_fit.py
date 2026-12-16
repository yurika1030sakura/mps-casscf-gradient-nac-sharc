"""Optional SVD refinement of the small shifted reference residual.

The tested recipe starts from the usual fitted (H-E)|Psi>, then performs a
two-site forward fit with explicit SVD splitting and zero amplitude cutoff.
It changes neither the reference nor the response rank. Full response and
derivative acceptance still require their independent certificates.
"""
import time
from uuid import uuid4
import numpy as np


def validate_settings(policy, sweeps, tol):
    if policy not in {'legacy', 'svd_refine'}:
        raise ValueError('reference_residual_fit must be legacy or svd_refine')
    if isinstance(sweeps, bool) or not isinstance(sweeps, (int, np.integer)) or sweeps <= 0:
        raise ValueError('reference_residual_svd_sweeps must be a positive integer')
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError('reference_residual_svd_tol must be positive and finite')


def two_site_reference(obj, state):
    """Copy a completed reference; never relayout an interrupted sweep."""
    if int(state.center) not in {0, int(state.n_sites)-int(state.dot), int(state.n_sites)-1}:
        raise ValueError('SVD reference refinement requires a completed boundary MPS')
    with obj._use_su2_frame():
        private = obj._copy_mps(state, obj._new_tag('REF-SVD-INPUT'))
        private, _ = obj._driver_su2.adjust_mps(private, dot=2)
    return private


def refine_sigma(obj, mpo, state, initial, *, root):
    """Forward application only; preserve all caller-owned input tensors."""
    started = time.monotonic()
    with obj._use_su2_frame():
        driver = obj._driver_su2
        if getattr(driver, 'mpi', None) is not None:
            raise NotImplementedError('Reference SVD refinement is validated for serial/OpenMP drivers')
        bra = obj._copy_mps(initial, obj._new_tag('REF-SVD-BRA'))
        ket = obj._copy_mps(state, obj._new_tag('REF-SVD-KET'))
        if bra.dot != 2 or ket.dot != 2 or bra.info.tag == ket.info.tag:
            raise ValueError('SVD fit requires independent two-site operands')
        bw = driver.bw
        driver.align_mps_center(bra, ket)
        env = bw.bs.MovingEnvironment(mpo, bra, ket, 'REF-SVD-'+uuid4().hex[:12])
        env.delayed_contraction = bw.b.OpNamesSet.normal_ops()
        env.cached_contraction = True
        env.init_environments(False)
        fit = bw.bs.Linear(None, env, bw.b.VectorUBond([obj._m_compress]),
                           bw.b.VectorUBond([int(ket.info.bond_dim)]))
        fit.decomp_type = bw.b.DecompositionTypes.SVD
        fit.cutoff = 0.
        fit.iprint = 0
        fit.linear_conv_thrds = bw.VectorFP([1e-6]*4+[1e-7])
        fit.linear_max_iter = 4100
        fit.linear_soft_max_iter = 4000
        fit.right_weight = 0.
        value = float(fit.solve(obj._reference_residual_svd_sweeps,
                                ket.center == 0, obj._reference_residual_svd_tol))
        if not np.isfinite(value):
            raise FloatingPointError('Nonfinite SVD reference-residual fit')
        if driver.clean_scratch:
            env.remove_partition_files()
    return bra, dict(root=int(root), decomposition='SVD', cutoff=0., rank=int(obj._m_compress),
        sweeps=obj._reference_residual_svd_sweeps, tol=obj._reference_residual_svd_tol,
        native_fit_value=value, wall_s=time.monotonic()-started,
        scope='Reference-residual construction only; not a response or derivative certificate')
