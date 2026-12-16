"""Explicit, spin-aware dense readout for small-space validation/compatibility.

SU(2) configuration-state functions are not individual spin determinants.
Transform the MPS to the requested Sz sector before reading determinant
coefficients. Production MPS-only calculations must never call this module.
"""
from __future__ import annotations
import numpy as np


def su2_roots_to_fci(driver, roots, ncas, nelec, *, scratch, stack_mem_mb,
                    threads, tag_prefix="DENSE-READ", cutoff=1e-14):
    from pyscf.fci import cistring
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes
    import block2
    from fci_free_guard import DenseBridgeSentinel, determinant_dimension, FCI_FREE_THRESHOLD
    from site_replacement_density import _pyscf_to_block2_sign

    DenseBridgeSentinel.mark("mps_dense_bridge.su2_roots_to_fci")
    if determinant_dimension(ncas, nelec) >= FCI_FREE_THRESHOLD:
        raise ValueError("Dense readout exceeds the implementation's determinant guard")
    na,nb=map(int,nelec)
    sa=list(cistring.make_strings(range(ncas),na));sb=list(cistring.make_strings(range(ncas),nb))
    ia={int(s):i for i,s in enumerate(sa)};ib={int(s):i for i,s in enumerate(sb)}
    saved_frame=driver.frame
    try:
        sz=DMRGDriver(scratch=str(scratch),clean_scratch=False,
                      stack_mem=int(stack_mem_mb)*1024*1024,n_threads=int(threads),symm_type=SymmetryTypes.SZ)
        sz.initialize_system(n_sites=int(ncas),n_elec=na+nb,spin=na-nb,orb_sym=[0]*int(ncas))
        arrays=[]
        for i,root in enumerate(roots):
            converted=driver.mps_change_to_sz(root,tag=f"{tag_prefix}-{i}",sz=na-nb)
            dets,coeffs=sz.get_csf_coefficients(converted,cutoff=float(cutoff),iprint=0)
            ci=np.zeros((len(sa),len(sb)))
            for det,coef in zip(dets,coeffs):
                # With cutoff=0 block2 can enumerate the entire occupation
                # grid, including exactly zero entries outside this sector.
                # They have no support. Never discard a nonzero coefficient,
                # however small, before validating its electron sector.
                if float(coef) == 0.0:
                    continue
                aa=bb=0
                for site,occ in enumerate(det):
                    if int(occ) in (1,3):aa |= 1 << site
                    if int(occ) in (2,3):bb |= 1 << site
                if aa not in ia or bb not in ib:
                    raise ValueError("Converted determinant is outside the requested electron sector")
                ci[ia[aa],ib[bb]] += _pyscf_to_block2_sign(aa,bb,ncas)*float(coef)
            norm=float(np.linalg.norm(ci))
            if not np.isfinite(ci).all() or not np.isfinite(norm) or norm <= 1e-14:
                raise ValueError("SU2-to-Sz readout produced a null or nonfinite state")
            arrays.append(ci/norm)
        return arrays
    finally:
        block2.Global.frame=saved_frame
