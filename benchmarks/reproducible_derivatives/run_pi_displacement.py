"""Independent energy-only displacement from an immutable polyene reference.

The analytic gradient is never read. Each point restores the same central MPS
seed into its own scratch, optimizes its own displaced Hamiltonian, and saves
all energies and qualification measurements without selecting on agreement.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import tarfile
import time
import traceback
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src/dmrg_analytic_dev'),str(ROOT/'sharc_interface'),str(ROOT/'benchmarks/large_active_space')]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--reference',type=Path,required=True)
    ap.add_argument('--reference-sha256',required=True)
    ap.add_argument('--h',type=float,required=True)
    ap.add_argument('--sign',type=int,choices=[-1,1],required=True)
    ap.add_argument('--direction',choices=['bla','central_cc','single_cc'],required=True)
    ap.add_argument('--tight',action='store_true')
    ap.add_argument('--dav-thrd',type=float,default=None,
                    help='Explicit block2 local Davidson threshold; recorded independently of sweep tolerance')
    ap.add_argument('--threads',type=int,default=1)
    ap.add_argument('--stack-mb',type=int,default=6000)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise SystemExit('Requires Slurm allocation')
    if not np.isfinite(args.h) or args.h<=0:raise SystemExit('Positive finite h required')
    ref=args.reference.resolve();ref_file=ref/'reference.npz'
    if sha(ref_file)!=args.reference_sha256:raise SystemExit('Changed reference orbitals/geometry')
    source=json.loads((ref/'result.json').read_text())
    if not source.get('complete') or not source.get('build',{}).get('converged'):
        raise SystemExit('Reference build incomplete or unqualified')
    config=source['arguments']
    if not source.get('reference_root_tags'):
        raise SystemExit('Reference does not contain exported final MPS roots')
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=False)
    result={'protocol':'independent_pi_displacement_v1','reference':str(ref),'reference_sha256':args.reference_sha256,
            'seed_archive_sha256':sha(ref/'reference_mps.tar.gz'),'h_Bohr':args.h,'sign':args.sign,
            'direction':args.direction,'tightened':args.tight,'davidson_threshold_override':args.dav_thrd,
            'complete':False,'pass':False,
            'job':os.environ['SLURM_JOB_ID'],'driver_sha256':sha(Path(__file__))}
    t0=time.monotonic()
    def save():
        result['wall_s']=time.monotonic()-t0
        tmp=args.out/'result.tmp.json';tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');os.replace(tmp,args.out/'result.json')
    save()
    try:
        from pyscf import gto
        import fd_validation as fdv
        from certified_engine import build_robust
        from run_cas_directional_fd import named_directions
        from fci_free_guard import DenseBridgeSentinel
        from cross_geometry_overlap import cross_geometry_raw_overlap_matrix
        from scipy.optimize import linear_sum_assignment
        from types import SimpleNamespace
        with np.load(ref_file,allow_pickle=False) as z:
            atoms=z['atoms'].tolist();coords=z['coords_bohr'];mo=z['mo'];ncas=int(z['ncas']);nelec=tuple(map(int,z['nelecas']));nc=int(z['ncore'])
        q=named_directions(atoms,coords)[args.direction]
        if abs(np.linalg.norm(q)-1)>1e-12:raise RuntimeError('Direction normalization failed')
        shifted=coords+args.sign*args.h*q
        mol0=gto.M(atom=list(zip(atoms,coords)),unit='Bohr',basis='sto-3g',spin=0,verbose=0)
        molp=gto.M(atom=list(zip(atoms,shifted)),unit='Bohr',basis='sto-3g',spin=0,verbose=0)
        guess,projection=fdv.project_mo_to_new_geometry(mol0,molp,mo)
        mpsdir=args.out/'mps';mpsdir.mkdir()
        with tarfile.open(ref/'reference_mps.tar.gz','r:gz') as archive:
            for member in archive.getmembers():
                if not member.isfile() or Path(member.name).name!=member.name:
                    raise ValueError('Invalid reference archive member')
                with archive.extractfile(member) as inp,(mpsdir/member.name).open('wb') as out:
                    import shutil
                    shutil.copyfileobj(inp,out)
        nr=int(config['nroots'])
        base_orbital_tol=float(config.get('orbital_tol',source['build']['orbital_gradient_tolerance']))
        mol,mc,solver,build=build_robust(atoms,shifted,basis='sto-3g',ncas=ncas,nelecas=nelec,
             nroots=nr,weights=[1/nr]*nr,mo_guess=guess,max_bond_dim=int(config['state_m']),
             force_fci_free=True,threads=args.threads,stack_mem_mb=args.stack_mb,dmrg_seed=int(config['seed']),
             mps_persistent_dir=mpsdir,dmrg_sweep_tol=1e-11 if args.tight else 1e-10,
             dmrg_davidson_tol=args.dav_thrd,
             orbital_gradient_tol=base_orbital_tol*(.1 if args.tight else 1.0))
        cross=gto.intor_cross('int1e_ovlp',mol0,mol)
        sig=float(np.linalg.svd(mo[:,nc:nc+ncas].T@cross@mc.mo_coeff[:,nc:nc+ncas],compute_uv=False).min())
        raw_energy=np.asarray(build['e_states'])
        driver=mc.fcisolver._driver
        point_tags=[]
        for i,ket in enumerate(mc.fcisolver._kets):
            tag=f'POINTROOT{i}'
            saved=driver.copy_mps(ket,tag);saved.save_data();point_tags.append(tag)
        refs=[driver.load_mps(tag) for tag in source['reference_root_tags']]
        identity=driver.get_identity_mpo()
        refobj=SimpleNamespace(_driver_su2=driver,_su2_frame=driver.frame,_state_mps=refs,
                 _mps_overlap=lambda a,b:float(driver.expectation(a,identity,b)))
        dispobj=SimpleNamespace(_driver_su2=driver,_su2_frame=driver.frame,_state_mps=list(mc.fcisolver._kets))
        overlaps,_,transport=cross_geometry_raw_overlap_matrix(refobj,dispobj,mol0,mol,mo,mc.mo_coeff,
                 nc,ncas,nr,host_frame=driver.frame,tag='FD-STATE-CHECK-')
        ii,jj=linear_sum_assignment(-np.abs(overlaps))
        permutation=np.empty(nr,dtype=int);permutation[ii]=jj
        matched=np.abs(overlaps[ii,jj])
        state_sigma=float(np.linalg.svd(overlaps,compute_uv=False).min())
        energy=raw_energy[permutation]
        checks={'stationary':bool(build['converged']),'build_health':build['build_health']['overall']!='FAIL',
                'finite_energies':bool(np.isfinite(energy).all()),'active_subspace':sig>=.98,
                'state_subspace':state_sigma>=.95,'matched_states':bool(np.min(matched)>=.90),
                'matched_shift_policy':build['level_shift_used']==source['build']['level_shift_used'],
                'ground_root_order':bool(np.all(energy[0]<=energy[1:]+1e-8)),
                'ground_root_gap':bool(np.min(energy[1:]-energy[0])>=1e-3),
                'no_dense_bridge':not DenseBridgeSentinel.used}
        result.update(build=build,e_states=energy.tolist(),raw_e_states=raw_energy.tolist(),active_sigma_min=sig,checks=checks,
                      raw_state_overlaps=overlaps.tolist(),state_permutation=permutation.tolist(),
                      point_root_tags=point_tags,
                      minimum_matched_state_overlap=float(np.min(matched)),state_subspace_sigma_min=state_sigma,
                      orbital_transport=transport)
        result['pass']=all(checks.values())
        np.savez(args.out/'point.npz',mo=mc.mo_coeff,coords_bohr=shifted,q=q,e_states=energy)
    except Exception as exc:result.update(error=repr(exc),traceback=traceback.format_exc())
    result['complete']=True;save();print(json.dumps({k:result.get(k) for k in ['pass','error','wall_s']}))
    return 0 if result['pass'] else 1


if __name__=='__main__':raise SystemExit(main())
