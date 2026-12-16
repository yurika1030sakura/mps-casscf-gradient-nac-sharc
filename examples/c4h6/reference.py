"""Fresh MPS reference from XYZ, using the frozen paper build_robust path."""
import tarfile
import time
from common import stage_main, save, check


def run(a,d,atoms,coords,r):
    import numpy as np
    from pyscf import gto,scf,lo,lib
    from run_polyene_beyond_fci import select_pi_active
    from certified_engine import build_robust
    from reference_stationarity import certify_stored_mps_roots, stored_reference_orbital_gradient
    from fci_free_guard import DenseBridgeSentinel
    lib.num_threads(d['threads'])
    DenseBridgeSentinel.reset()
    t=time.monotonic()
    mol=gto.M(atom=list(zip(atoms,coords)),unit='Bohr',basis=d['basis'],spin=0,verbose=0)
    mf=scf.RHF(mol).run(conv_tol=1e-12)
    check(mf.converged,'Initial RHF failed')
    ncas,nelecas,mo=select_pi_active(mol,mf,4)
    nc=(mol.nelectron-nelecas)//2
    before=mo[:,nc:nc+ncas].copy()
    loc=lo.Boys(mol,before);loc.conv_tol=1e-10
    active=loc.kernel()
    centers=np.einsum('pi,xpq,qi->ix',active,mol.intor('int1e_r',comp=3),active)
    order=np.lexsort((centers[:,2],centers[:,1],centers[:,0]))
    mo[:,nc:nc+ncas]=active[:,order]
    sigma=float(np.linalg.svd(before.T@mol.intor('int1e_ovlp')@mo[:,nc:nc+ncas],compute_uv=False).min())
    check(sigma>=1-1e-8,'Localization changed the selected pi subspace')
    r['initial_active_projector_sigma_min']=sigma
    np.savez(a.out/'initial_reference.npz',mo=mo,coords_bohr=coords,atoms=np.array(atoms))
    r['timing_s']={'RHF_selection_localization':time.monotonic()-t}
    save(a.out/'result.json',r)
    t=time.monotonic()
    mol,mc,sol,build=build_robust(atoms,coords,basis=d['basis'],ncas=ncas,nelecas=nelecas,
        nroots=3,weights=d['weights'],mo_guess=mo,max_bond_dim=d['state_M'],force_fci_free=True,
        threads=d['threads'],stack_mem_mb=d['stack_mb'],dmrg_seed=d['seed'],
        mps_persistent_dir=a.out/'mps',dmrg_sweep_tol=d['dmrg_sweep_tol'],dmrg_davidson_tol=d['dmrg_davidson_tol'],
        orbital_gradient_tol=d['orbital_solver_target'])
    r['timing_s']['SA_DMRG_CASSCF_build']=time.monotonic()-t
    r['build']=build
    check(build['converged'] and build['build_health']['overall']!='FAIL','Reference build did not qualify')
    check(build['dense_fci_seed_used'] is False,'DMRG build used FCI orbitals')
    gram=certify_stored_mps_roots(sol._driver,sol._kets,expected_sites=ncas,expected_target=sol._driver.target)
    gnorm=float(np.linalg.norm(stored_reference_orbital_gradient(mc)))
    check(gnorm<=d['criteria']['orbital_gradient'],'Stored MPS orbital gradient failed')
    r['stored_root_check']={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in gram.items()}
    r['stored_orbital_gradient_norm']=gnorm
    tags=[]
    for i,ket in enumerate(sol._kets):
        tag=f'REFROOT{i}';obj=sol._driver.copy_mps(ket,tag);obj.save_data();tags.append(tag)
    with tarfile.open(a.out/'reference_mps.tar.gz','w:gz') as archive:
        for p in sorted((a.out/'mps').glob('*REFROOT*')):
            if p.is_file():archive.add(p,arcname=p.name)
    np.savez(a.out/'reference.npz',mo=mc.mo_coeff,e_states=mc.e_states,coords_bohr=coords,
        atoms=np.array(atoms),ncore=mc.ncore,ncas=mc.ncas,nelecas=mc.nelecas)
    DenseBridgeSentinel.assert_not_used('Fresh native reference')
    r.update(protocol='independent_pi_reference_v1',arguments={'state_m':d['state_M'],'nroots':3},
        system={'basis':d['basis'],'charge':0,'spin':0},reference_root_tags=tags,
        reference_qualified=True,derivatives_qualified=False,dense_bridge=DenseBridgeSentinel.report(),passed=True)


if __name__=='__main__':raise SystemExit(stage_main(run))
