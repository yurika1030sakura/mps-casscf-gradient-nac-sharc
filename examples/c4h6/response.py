"""Frozen SVD/flexible response with independent same/higher-capacity checks."""
import json
import time
from common import stage_main, save, check


def configure(sol,rank):
    sol.response_m_compress=rank;sol.mps_fit_rank_policy='response'
    sol.reference_residual_mode='shifted';sol.mps_fit_tol=1e-10;sol.mps_fit_sweeps=10
    sol.mps_fit_cutoff=0.;sol.reference_residual_fit='svd_refine'
    sol.reference_residual_svd_sweeps=20;sol.reference_residual_svd_tol=1e-18
    sol.certificate_norm_mode='direct_sum';sol.certificate_norm_max_bytes=2**30


def run(a,d,atoms,coords,r):
    import numpy as np
    from pyscf import lib
    from native_reference import restore_pi_reference
    from analytic_cp_sharc import _make_mps_krylov_response,assemble_grad_nac_from_mps_responses
    from flexible_response import solve_response_flexible
    from cp_dmrg_response_mps_krylov import MPSKrylovVector
    from certified_response import certify_response
    from fci_free_guard import DenseBridgeSentinel
    lib.num_threads(d['threads']);DenseBridgeSentinel.reset()
    t=time.monotonic()
    mol,mc,sol,identity=restore_pi_reference(a.reference,a.out/'mps',threads=d['threads'],stack_mem_mb=d['stack_mb'])
    check(np.allclose(mol.atom_coords(),coords,rtol=0,atol=1e-12),'Reference geometry differs from input')
    r.update(restoration=identity,timing_s={'reference_reload':time.monotonic()-t})
    configure(sol,d['response_M']);obj=_make_mps_krylov_response(mc);nac=a.quantity=='nac'
    t=time.monotonic()
    state = int(a.quantity == 's1')
    best,cert=solve_response_flexible(obj,state=None if nac else state,nac_pair=(0,1) if nac else None,
        tol=d['criteria']['response'],max_iter=24,restart=8,check_every=4,inner_rank=d['inner_M'],
        ci_max_iter=8,ci_rtol=.05,ci_inner_solver='multiply',verbose=True)
    r['timing_s']['response_solve']=time.monotonic()-t;r['certificate']=cert.to_dict()
    save(a.out/'result.json',r)
    check(cert.converged and cert.extra['residual_arithmetic']['mode']=='direct_sum','Full response residual failed')
    for name,cap,tol in [('legacy_cutoff_same_rank',d['response_M'],d['criteria']['response']),
                         ('legacy_cutoff_higher_rank',d['higher_M'],d['criteria']['higher_response'])]:
        t=time.monotonic();sol.response_m_compress=cap;sol.reference_residual_fit='legacy';sol.mps_fit_cutoff=1e-24
        cold=_make_mps_krylov_response(mc)
        checked=MPSKrylovVector(cold,best.kappa.copy(),[cold._copy_mps(c,tag=cold._new_tag('USER-CHECK')) for c in best.ci_mps])
        c=certify_response(cold,checked,state=state,tol=tol,solver=name,rhs_kind='nac' if nac else 'grad',nac_pair=(0,1) if nac else None)
        r[name]=c.to_dict();r['timing_s'][name]=time.monotonic()-t;save(a.out/'result.json',r)
        check(c.converged,name+' residual failed')
    configure(sol,d['response_M']);key=('nac',(0,1)) if nac else ('grad',state)
    t=time.monotonic();arr=assemble_grad_nac_from_mps_responses(mc,obj,{key:best},
        gradient_states=[] if nac else [state],nac_pairs=[(0,1)] if nac else [])
    value=arr['nac'][(0,1)] if nac else arr['grad'][state]
    r['timing_s']['derivative_assembly']=time.monotonic()-t
    exact_meta=json.loads((a.exact/'result.json').read_text())
    check(exact_meta['complete'] and exact_meta['passed'] and exact_meta['input_sha256']==d['_input_sha256'],'Independent FCI identity mismatch')
    with np.load(a.exact/'exact_arrays.npz',allow_pickle=False) as z:
        exact=z['nac' if nac else ('s1' if state else 'grad')];check(np.array_equal(z['coords_bohr'],coords),'FCI geometry mismatch')
    check(value.shape==exact.shape==(len(atoms),3) and np.isfinite(value).all(),'Invalid Cartesian derivative')
    phase=1 if np.linalg.norm(value-exact)<=np.linalg.norm(value+exact) else -1
    error=float(np.linalg.norm(value-phase*exact)) if nac else float(np.max(np.abs(value-exact)))
    limit=d['criteria']['FCI_nac_l2_Bohr_inv' if nac else 'FCI_gradient_max_Eh_Bohr']
    np.savez(a.out/'derivative.npz',value=value,exact=exact,coords_bohr=coords)
    DenseBridgeSentinel.assert_not_used('MPS derivative stage')
    r.update(quantity=a.quantity,FCI_error=error,FCI_error_threshold=limit,global_NAC_phase=phase if nac else None,
        dense_bridge=DenseBridgeSentinel.report(),passed=error<limit)
    check(r['passed'],'Independent FCI derivative comparison failed')


if __name__=='__main__':raise SystemExit(stage_main(run))
