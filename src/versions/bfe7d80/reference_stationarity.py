"""Check the stored electronic reference without silently solving another one."""
from __future__ import annotations
import numpy as np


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
