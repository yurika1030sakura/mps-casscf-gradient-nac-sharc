"""Restore a frozen molecular MPS reference without reoptimizing its orbitals.

Intended for matched response-M/solver comparisons. The actual MPS roots,
orbital array, geometry and electronic model are reconstructed and checked;
an energy-only agreement is not used as a stationarity certificate.
"""
from pathlib import Path
import hashlib
import json
import tarfile
import shutil
import numpy as np


def restore_pi_reference(reference_dir, scratch_dir, *, threads=1, stack_mem_mb=6000):
    from pyscf import gto,scf,mcscf,ao2mo
    from pyblock2.driver.core import DMRGDriver,SymmetryTypes
    from dmrg_fcisolver import MPSAsFCISolver
    from fci_free_guard import DenseBridgeSentinel

    ref=Path(reference_dir);scratch=Path(scratch_dir)
    source=json.loads((ref/'result.json').read_text())
    if source.get('protocol')!='independent_pi_reference_v1':
        raise ValueError('Unsupported reference protocol; electronic model must be explicit')
    if not source.get('build',{}).get('converged') or not source.get('reference_root_tags'):
        raise ValueError('A qualified build and final exported roots are required')
    with np.load(ref/'reference.npz',allow_pickle=False) as z:
        atoms=z['atoms'].tolist();coords=z['coords_bohr'];mo=z['mo'];energies=z['e_states']
        ncas=int(z['ncas']);nelec=tuple(map(int,z['nelecas']));ncore=int(z['ncore'])
    scratch.mkdir(parents=True,exist_ok=False)
    with tarfile.open(ref/'reference_mps.tar.gz','r:gz') as archive:
        for member in archive.getmembers():
            if not member.isfile() or Path(member.name).name!=member.name:
                raise ValueError('Invalid reference archive member')
            with archive.extractfile(member) as inp,(scratch/member.name).open('wb') as out:
                shutil.copyfileobj(inp,out)
    model=source.get('system',{'basis':'sto-3g','charge':0,'spin':0})
    mol=gto.M(atom=list(zip(atoms,coords)),unit='Bohr',basis=model['basis'],charge=model['charge'],spin=model['spin'],verbose=0)
    mf=scf.RHF(mol).run(conv_tol=1e-12)
    if not mf.converged:raise RuntimeError('SCF setup failed')
    if np.max(np.abs(mo.T@mol.intor('int1e_ovlp')@mo-np.eye(mo.shape[1])))>1e-8:
        raise RuntimeError('Reference orbitals do not match the geometry/basis')
    nr=len(energies);weights=[1/nr]*nr
    mc=mcscf.CASSCF(mf,ncas,nelec)
    if mc.ncore!=ncore:raise RuntimeError('Core/active partition mismatch')
    sol=MPSAsFCISolver(mol,bond_dim=int(source['arguments']['state_m']),n_threads=threads,stack_mem_mb=stack_mem_mb,
                      mps_native_rdms=True,skip_kernel_fci_conversion=True,force_dmrg=True,dmrg_symm_su2=True,
                      mps_persistent_dir=str(scratch))
    sol.nroots=nr;sol.fix_spin_(ss=0);mc.fcisolver=sol;mc=mc.state_average_(weights);sol=mc.fcisolver
    mc.mo_coeff=mo
    h1,ecore=mc.get_h1eff(mo);eri=mc.get_h2eff(mo)
    driver=DMRGDriver(scratch=str(scratch),clean_scratch=False,stack_mem=stack_mem_mb*1024*1024,
                      n_threads=threads,symm_type=SymmetryTypes.SU2)
    driver.initialize_system(n_sites=ncas,n_elec=sum(nelec),spin=0,orb_sym=[0]*ncas)
    mpo=driver.get_qc_mpo(h1,ao2mo.restore(1,eri,ncas),ecore=float(ecore),iprint=0)
    kets=[driver.load_mps(tag) for tag in source['reference_root_tags']]
    if len(kets)!=nr:raise ValueError('Reference root count does not match the stored energies')
    from reference_stationarity import certify_stored_mps_roots
    overlap=certify_stored_mps_roots(driver,kets,expected_sites=ncas,expected_target=driver.target)
    norms=overlap['norms']
    measured=np.array([driver.expectation(k,mpo,k) for k in kets],dtype=float)/norms
    if not np.isfinite(measured).all() or np.max(np.abs(norms-1))>1e-8 or np.max(np.abs(measured-energies))>1e-8:
        raise RuntimeError('Reference MPS/energy identity did not reproduce')
    sol._driver=driver;sol._mpo=mpo;sol._kets=kets;sol._scratch=str(scratch);sol._used_dmrg=True
    sol.e_states=measured.tolist();sol.e_tot=sol.e_states
    mc.ci=[np.array([float(i)]) for i in range(nr)];sol._last_ci=list(mc.ci)
    mc.e_tot=float(np.dot(weights,measured));mc.e_cas=mc.e_tot-float(ecore)
    from reference_stationarity import stored_reference_orbital_gradient
    gnorm=float(np.linalg.norm(stored_reference_orbital_gradient(mc)))
    tol=source['build']['orbital_gradient_tolerance']
    if not np.isfinite(gnorm) or gnorm>tol:raise RuntimeError('Restored orbital stationarity did not pass')
    mc.conv_tol_grad=float(tol)
    mc.converged=True
    info={'reference':str(ref),'source_npz_sha256':hashlib.sha256((ref/'reference.npz').read_bytes()).hexdigest(),
          'root_archive_sha256':hashlib.sha256((ref/'reference_mps.tar.gz').read_bytes()).hexdigest(),
          'max_energy_identity_error_Eh':float(np.max(np.abs(measured-energies))),
          'root_norms':norms.tolist(),'orbital_gradient_norm':gnorm,'orbital_gradient_tolerance':tol,
          'reference_root_gram':overlap['gram'].tolist(),
          'root_orthogonality_error':overlap['orthogonality_error'],
          'root_orthogonality_tolerance':overlap['orthogonality_tolerance'],
          'orbital_reoptimization_performed':False,'ci_reoptimization_performed':False,
          'stationarity_source':'RDMs of the stored REFROOT MPSs; no CASCI refresh',
          'dense_bridge':DenseBridgeSentinel.report()}
    return mol,mc,sol,info
