"""Independent FCI optimization from the original HF/localized orbitals."""
import json
import time
from common import stage_main, save, check


def run(a,d,atoms,coords,r):
    import numpy as np
    from pyscf import gto,scf,mcscf,fci,lib
    from pyscf.nac.sacasscf import NonAdiabaticCouplings
    from scipy.optimize import linear_sum_assignment
    lib.num_threads(d['threads'])
    src=json.loads((a.reference/'result.json').read_text())
    check(src['passed'] and src['complete'],'MPS reference stage was not successful')
    check(src['input_sha256']==d['_input_sha256'],'Input identity mismatch')
    with np.load(a.reference/'initial_reference.npz',allow_pickle=False) as z:initial=z['mo']
    mol=gto.M(atom=list(zip(atoms,coords)),unit='Bohr',basis=d['basis'],spin=0,verbose=0)
    mf=scf.RHF(mol).run(conv_tol=1e-12);check(mf.converged,'FCI RHF setup failed')
    mc=mcscf.CASSCF(mf,4,(2,2));mc.fix_spin_(ss=0);mc=mc.state_average_(d['weights'])
    mc.conv_tol=1e-14;mc.conv_tol_grad=d['fci_orbital_solver_target'];mc.max_cycle_macro=200
    mc.ah_start_tol=1e-13;mc.ah_start_cycle=8;mc.ah_lindep=1e-28;mc.ah_conv_tol=1e-26
    mc.fcisolver.conv_tol=1e-14;mc.fcisolver.conv_tol_residual=d['fci_ci_residual_solver_target']
    mc.fcisolver.max_cycle=200;mc.fcisolver.lindep=1e-28;mc.fcisolver.max_space=100
    t=time.monotonic();mc.kernel(initial)
    def gradnorm(obj):
        return float(np.linalg.norm(obj.get_grad(casdm1_casdm2=obj.fcisolver.make_rdm12(obj.ci,4,(2,2)))))
    if not mc.converged or gradnorm(mc)>d['fci_orbital_solver_target']:
        mo,ci=mc.mo_coeff,mc.ci;mc=mc.newton()
        mc.conv_tol=1e-14;mc.conv_tol_grad=d['fci_orbital_solver_target'];mc.max_cycle_macro=100
        mc.ah_lindep=1e-28;mc.ah_conv_tol=1e-26;mc.kernel(mo,ci0=ci)
    r['timing_s']={'independent_FCI_CASSCF':time.monotonic()-t}
    gnorm=gradnorm(mc)
    check(mc.converged and gnorm<=d['criteria']['FCI_orbital_gradient'],'Independent FCI orbitals failed')
    old=np.asarray(src['build']['e_states']);new=np.asarray(mc.e_states)
    rows,cols=linear_sum_assignment(np.abs(old[:,None]-new[None,:]));perm=np.empty(3,int);perm[rows]=cols
    check(np.max(np.abs(old-new[perm]))<=d['criteria']['FCI_state_energy_difference_Eh'],'Independent electronic branches disagree')
    h1,ecore=mc.get_h1eff();h2=mc.get_h2eff();heff=fci.direct_spin1.absorb_h1e(h1,h2,4,(2,2),.5)
    residuals=[];spins=[]
    for energy,ci in zip(new,mc.ci):
        residuals.append(float(np.linalg.norm(fci.direct_spin1.contract_2e(heff,ci,4,(2,2))-(energy-ecore)*ci)))
        spins.append(float(fci.spin_op.spin_square0(ci,4,(2,2))[0]))
    check(max(residuals)<=d['criteria']['FCI_CI_residual_Eh'] and max(map(abs,spins))<1e-8,'Independent FCI states failed')
    t=time.monotonic();go=mc.nuc_grad_method();go.conv_rtol=1e-10;go.conv_atol=1e-12;go.max_cycle=200
    grad=go.kernel(state=int(perm[0]));r['timing_s']['FCI_gradient']=time.monotonic()-t
    t=time.monotonic();no=NonAdiabaticCouplings(mc);no.conv_rtol=1e-10;no.conv_atol=1e-12;no.max_cycle=200
    nac=no.kernel(state=(int(perm[0]),int(perm[1])),use_etfs=False,mult_ediff=False)
    r['timing_s']['FCI_NAC']=time.monotonic()-t
    check(go.converged and no.converged,'Independent FCI derivative response failed')
    check(np.isfinite(grad).all() and np.isfinite(nac).all(),'Nonfinite FCI derivative')
    s1_response = mc.nuc_grad_method()
    s1_response.conv_rtol = 1e-10
    s1_response.conv_atol = 1e-12
    s1_response.max_cycle = 200
    s1 = s1_response.kernel(state=int(perm[1]))
    check(s1_response.converged and np.isfinite(s1).all(), 'Independent S1 gradient failed')
    np.savez(a.out/'exact_arrays.npz',s1=s1,mo=mc.mo_coeff,e_states=new,grad=grad,nac=nac,coords_bohr=coords,
        **{f'ci_{i}':v for i,v in enumerate(mc.ci)})
    r.update(passed=True,exact_reference_converged=True,orbital_gradient_norm=gnorm,
        state_assignment=perm.tolist(),state_energy_differences_Eh=(old-new[perm]).tolist(),
        ci_eigen_residuals_Eh=residuals,state_spin_squared=spins,
        gradient_response_converged=bool(go.converged),nac_response_converged=bool(no.converged),
        source='Independent FCI optimization from the shared original HF/localized guess; no MPS-optimized orbital seed')


if __name__=='__main__':raise SystemExit(stage_main(run))
