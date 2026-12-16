"""Optional state-specific one-site polishing with protected reference MPSs."""
from __future__ import annotations
import time
from uuid import uuid4
import numpy as np
from reference_stationarity import certify_stored_mps_roots


def polish_orthogonal_roots(driver, mpo, roots, *, bond_dim, sweeps,
                            davidson_tol=1e-15, sweep_tol=1e-13,
                            davidson_max_iter=4000, davidson_def_max_size=80):
    """Use block2's orthogonal state-specific mode without a penalty weight.

    This is a variational solve at fixed orbitals, not a post hoc overlap
    rescaling. It guarantees only the checked norm/overlap criteria; finite-M
    eigenstate and orbital accuracy require separate validation.
    """
    if driver.mpi is not None:
        raise NotImplementedError('Orthogonal polishing currently requires one process')
    if isinstance(sweeps,bool) or int(sweeps)!=sweeps or sweeps<1:
        raise ValueError('Polishing sweeps must be a positive integer')
    prefix='ORTH-'+uuid4().hex[:12]
    identity=driver.get_identity_mpo();finished=[];records=[];energies=[]
    def overlap(a,b,tag):
        return float(driver.expectation(driver.copy_mps(a,tag+'B'),identity,
                                        driver.copy_mps(b,tag+'K'),iprint=0))
    for i,source in enumerate(roots):
        started=time.monotonic()
        ket=driver.copy_mps(source,f'{prefix}-ROOT{i}')
        ket,forward=driver.adjust_mps(ket,dot=1)
        projectors=[driver.copy_mps(p,f'{prefix}-PJ{i}-{j}') for j,p in enumerate(finished)]
        projectors=[driver.adjust_mps(p,dot=1)[0] for p in projectors]
        driver.dmrg(mpo,ket,n_sweeps=-1,bond_dims=[int(bond_dim)]*int(sweeps),
            noises=[0.]*int(sweeps),thrds=[float(davidson_tol)]*int(sweeps),
            tol=float(sweep_tol),dav_max_iter=davidson_max_iter,
            dav_def_max_size=davidson_def_max_size,proj_mpss=projectors or None,
            proj_weights=[5.]*len(projectors) if projectors else None,
            store_wfn_spectra=False,iprint=0)
        dmrg=driver._dmrg;dmrg.state_specific=True
        dmrg.projection_weights=driver.bw.VectorFP([])
        def check_projectors(label):
            worst=0.
            for j,(p,original) in enumerate(zip(projectors,finished)):
                n=overlap(p,p,f'{prefix}-{label}N{i}-{j}')
                ov=overlap(p,original,f'{prefix}-{label}O{i}-{j}')
                worst=max(worst,abs(n-1),abs(abs(ov)-1))
            if not np.isfinite(worst) or worst>1e-8:
                raise RuntimeError('Projection reference changed during orthogonal polishing')
            return worst
        before=check_projectors('PRE')
        dmrg.me.init_environments(False)
        value=dmrg.solve(int(sweeps),forward,float(sweep_tol),0)
        ket.info.bond_dim=max(ket.info.bond_dim,int(bond_dim));ket.save_data()
        ket,_=driver.adjust_mps(ket,dot=1)
        after=check_projectors('POST')
        records.append({'state':i,'wall_s':time.monotonic()-started,
            'sweeps_executed':len(dmrg.energies),'projection_identity_error':max(before,after)})
        energies.append(float(value));finished.append(ket)
        driver._dmrg=None;del dmrg
    check=certify_stored_mps_roots(driver,finished,expected_target=driver.target,
                                  expected_sites=finished[0].n_sites)
    physical=[]
    for i,ket in enumerate(finished):
        e=driver.expectation(driver.copy_mps(ket,f'{prefix}-EB{i}'),mpo,
                             driver.copy_mps(ket,f'{prefix}-EK{i}'),iprint=0)
        physical.append(float(e)/float(check['norms'][i]))
    hamiltonian=np.diag(np.asarray(physical)*check['norms'])
    for i,a in enumerate(finished):
        for j in range(i+1,len(finished)):
            h=float(driver.expectation(driver.copy_mps(a,f'{prefix}-HB{i}-{j}'),mpo,
                    driver.copy_mps(finished[j],f'{prefix}-HK{i}-{j}'),iprint=0))
            hamiltonian[i,j]=hamiltonian[j,i]=h
    projected_residual=hamiltonian-check['gram']*np.asarray(physical)[None,:]
    return finished,energies,physical,{
        'method':'state_specific_orthogonal_one_site','bond_dim':int(bond_dim),
        'max_sweeps':int(sweeps),'records':records,
        'norm_error':check['norm_error'],'orthogonality_error':check['orthogonality_error'],
        'reference_hamiltonian_Eh':hamiltonian.tolist(),
        'projected_eigen_residual_Eh':float(np.max(np.abs(projected_residual))),
        'scope':'Root-overlap polishing only; not state-M or orbital convergence.'}
