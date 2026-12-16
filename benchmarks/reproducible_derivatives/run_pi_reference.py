"""Independent polyene reference/derivative pilot for the methods manuscript.

No 5m/6m inputs. Canonical and localized active-orbital representations are
explicit options; different optimized references are not called a matched
speedup benchmark. Derivatives are released only after residual checks at the
solve bond dimension and a larger reapplication bond dimension.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
import traceback
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src/dmrg_analytic_dev'),str(ROOT/'sharc_interface'),str(ROOT/'benchmarks/large_active_space')]


def plain(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return value.tolist()
    raise TypeError(type(value).__name__)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--ncarbon',type=int,required=True,choices=[4,8,12,16,20,24,30])
    ap.add_argument('--reference-only',action='store_true',
                    help='Qualify and export the electronic reference; do not run or certify derivatives')
    ap.add_argument('--layout',choices=['canonical','localized'],default='localized')
    ap.add_argument('--state-m',type=int,default=128)
    ap.add_argument('--response-m',type=int,default=256)
    ap.add_argument('--nroots',type=int,default=3)
    ap.add_argument('--seed',type=int,default=20260909)
    ap.add_argument('--threads',type=int,default=1)
    ap.add_argument('--stack-mb',type=int,default=6000)
    ap.add_argument('--response-tol',type=float,default=1e-6)
    ap.add_argument('--orbital-tol',type=float,default=1e-6)
    ap.add_argument('--response-seconds',type=float,default=3600)
    ap.add_argument('--nac',action='store_true')
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise SystemExit('Requires Slurm allocation')
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=False)
    os.environ['PYSCF_TMPDIR']=str(args.out);os.chdir(args.out)
    result={'protocol':'independent_pi_reference_v1','arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            'engine_root':str(ROOT),'commit':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
            'job':os.environ['SLURM_JOB_ID'],'complete':False,'pass':False,'records':[]}
    result['qualification_scope']='Response residual and output integrity; nuclear-derivative accuracy still requires independent FCI/FD comparisons.'
    # Hash imported source trees, including uncommitted files, rather than
    # claiming a commit alone identifies a development checkout.
    result['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
       for folder in [ROOT/'src/dmrg_analytic_dev',ROOT/'sharc_interface'] for p in sorted(folder.glob('*.py'))}
    for p in [Path(__file__),ROOT/'benchmarks/large_active_space/run_polyene_beyond_fci.py']:
        result['source_sha256'][str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    t0=time.monotonic()
    def save():
        result['wall_s']=time.monotonic()-t0
        result['max_rss_KiB']=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        tmp=args.out/'result.tmp.json';tmp.write_text(json.dumps(result,indent=2,default=plain,allow_nan=False)+'\n');os.replace(tmp,args.out/'result.json')
    save()
    try:
        from pyscf import gto,scf,lo
        import pyscf,scipy
        from run_polyene_beyond_fci import polyene_geometry,select_pi_active
        from certified_engine import build_robust
        from analytic_cp_sharc import _make_mps_krylov_response,assemble_grad_nac_from_mps_responses
        from certified_response import certify_response
        from cp_dmrg_response_mps_krylov import MPSKrylovVector
        from sweep_coupled_response import solve_state_sweep_schur
        from fci_free_guard import DenseBridgeSentinel
        geom=polyene_geometry(args.ncarbon)
        atoms=[a for a,_ in geom];coords=np.array([r for _,r in geom])*1.8897261246257702
        mol=gto.M(atom=geom,basis='sto-3g',spin=0,verbose=0)
        mf=scf.RHF(mol).run(conv_tol=1e-12)
        if not mf.converged:raise RuntimeError('Initial RHF failed')
        ncas,nelecas,mo=select_pi_active(mol,mf,args.ncarbon)
        nc=(mol.nelectron-nelecas)//2
        before=mo[:,nc:nc+ncas].copy()
        if args.layout=='localized':
            loc=lo.Boys(mol,before);loc.conv_tol=1e-10
            active=loc.kernel()
            rao=mol.intor('int1e_r',comp=3)
            centers=np.einsum('pi,xpq,qi->ix',active,rao,active)
            order=np.lexsort((centers[:,2],centers[:,1],centers[:,0]))
            mo[:,nc:nc+ncas]=active[:,order]
        ov=before.T@mol.intor('int1e_ovlp')@mo[:,nc:nc+ncas]
        result['initial_active_projector_sigma_min']=float(np.linalg.svd(ov,compute_uv=False).min())
        if result['initial_active_projector_sigma_min']<1-1e-8:raise RuntimeError('Localization changed active subspace')
        np.savez(args.out/'initial_reference.npz',mo=mo,coords_bohr=coords,atoms=np.array(atoms))
        result['software']={'pyscf':pyscf.__version__,'numpy':np.__version__,'scipy':scipy.__version__}
        print('Starting native SA-DMRG-CASSCF build',flush=True);save()
        mol,mc,solver,build=build_robust(atoms,coords,basis='sto-3g',ncas=ncas,nelecas=nelecas,
             nroots=args.nroots,weights=[1/args.nroots]*args.nroots,mo_guess=mo,max_bond_dim=args.state_m,
             force_fci_free=True,threads=args.threads,stack_mem_mb=args.stack_mb,dmrg_seed=args.seed,
             mps_persistent_dir=args.out/'mps',dmrg_sweep_tol=1e-10,orbital_gradient_tol=args.orbital_tol)
        result['build']=build
        if build['converged']:
            tags=[]
            for i,ket in enumerate(mc.fcisolver._kets):
                tag=f'REFROOT{i}'
                copied=mc.fcisolver._driver.copy_mps(ket,tag)
                copied.save_data()
                tags.append(tag)
            result['reference_root_tags']=tags
        np.savez(args.out/'reference.npz',mo=mc.mo_coeff,e_states=mc.e_states,coords_bohr=coords,
                 atoms=np.array(atoms),ncore=mc.ncore,ncas=mc.ncas,nelecas=mc.nelecas)
        save()
        if not build['converged'] or build['build_health']['overall']=='FAIL':raise RuntimeError('Reference failed qualification')
        if args.reference_only:
            result['dense_bridge']=DenseBridgeSentinel.report()
            result['reference_qualified']=not DenseBridgeSentinel.used
            result['derivatives_qualified']=False
            result['qualification_scope']='Electronic reference only; no gradient, NAC, response or state-M accuracy claim.'
            result['pass']=result['reference_qualified']
            result['complete']=True;save()
            print(json.dumps({k:result[k] for k in ['pass','reference_qualified','derivatives_qualified','wall_s']}))
            return 0 if result['pass'] else 1
        solver=mc.fcisolver;solver.response_m_compress=args.response_m
        obj=_make_mps_krylov_response(mc)
        print('Starting Schur gradient response',flush=True)
        response_started=time.monotonic()
        k,ci,info,meta=solve_state_sweep_schur(obj,0,orb_tol=1e-8,orb_max_iter=60,ci_tol=1e-11,
                ci_cr_max_iter=100,ci_m_loop=args.response_m,ci_schedule_final=[args.response_m]*2,
                residual_tol=args.response_tol,deadline_ts=time.time()+args.response_seconds,
                checkpoint_path=str(args.out/'response_checkpoint.npz'))
        z=MPSKrylovVector(obj,k,ci,label='PAPER-G0')
        response_wall=time.monotonic()-response_started
        cert=certify_response(obj,z,state=0,tol=args.response_tol,solver='sweep_schur',wall_s=response_wall,extra={'solver_metadata':meta})
        record={'quantity':'gradient','state':0,'certificate':cert.to_dict()};result['records'].append(record);save()
        accepted={}
        if cert.converged:
            solver.response_m_compress=2*args.response_m
            hi=_make_mps_krylov_response(mc)
            zhi=MPSKrylovVector(hi,k,ci,label='PAPER-CHECK-G0')
            check_started=time.monotonic()
            highcert=certify_response(hi,zhi,state=0,tol=args.response_tol,solver='reapply_at_double_response_M')
            highcert.wall_s=time.monotonic()-check_started
            record['higher_M_reapplication']=highcert.to_dict();save()
            if highcert.converged:accepted[('grad',0)]=z
        if args.nac and accepted:
            print('Starting global NAC response',flush=True)
            response_started=time.monotonic()
            k,ci,info,meta=obj.solve_nac_mps((0,1),tol=args.response_tol*.1,max_iter=120)
            zn=MPSKrylovVector(obj,k,ci,label='PAPER-NAC01')
            response_wall=time.monotonic()-response_started
            cn=certify_response(obj,zn,state=0,rhs_kind='nac',nac_pair=(0,1),tol=args.response_tol,solver='global_mps_krylov',wall_s=response_wall,extra={'solver_metadata':meta})
            rn={'quantity':'NAC','pair':[0,1],'certificate':cn.to_dict()};result['records'].append(rn);save()
            if cn.converged:
                solver.response_m_compress=2*args.response_m;hi=_make_mps_krylov_response(mc)
                zh=MPSKrylovVector(hi,k,ci,label='PAPER-CHECK-NAC01')
                check_started=time.monotonic()
                ch=certify_response(hi,zh,state=0,rhs_kind='nac',nac_pair=(0,1),tol=args.response_tol,solver='reapply_at_double_response_M')
                ch.wall_s=time.monotonic()-check_started
                rn['higher_M_reapplication']=ch.to_dict();save()
                if ch.converged:accepted[('nac',(0,1))]=zn
        if accepted:
            result['derivatives']=assemble_grad_nac_from_mps_responses(mc,obj,accepted,
                 gradient_states=[0] if ('grad',0) in accepted else [],nac_pairs=[(0,1)] if ('nac',(0,1)) in accepted else [])
            # tuple keys are not JSON keys; keep the original vectors in npz.
            arr=result.pop('derivatives')
            for values in (arr['grad'],arr['nac']):
                for value in values.values():
                    if np.shape(value)!=(len(atoms),3) or not np.isfinite(value).all():
                        raise RuntimeError('Derivative assembly produced an invalid Cartesian array')
            np.savez(args.out/'derivatives.npz',
                 **{f'grad_{k}':v for k,v in arr['grad'].items()},**{f'nac_{a}_{b}':v for (a,b),v in arr['nac'].items()})
            result['released_quantities']=[str(k) for k in accepted]
        result['dense_bridge']=DenseBridgeSentinel.report()
        result['pass']=bool(('grad',0) in accepted and (not args.nac or ('nac',(0,1)) in accepted) and not DenseBridgeSentinel.used)
    except Exception as exc:result.update(error=repr(exc),traceback=traceback.format_exc());print(traceback.format_exc(),flush=True)
    result['complete']=True;save();print(json.dumps({k:result.get(k) for k in ['pass','error','wall_s','max_rss_KiB']}));return 0 if result['pass'] else 1


if __name__=='__main__':raise SystemExit(main())
