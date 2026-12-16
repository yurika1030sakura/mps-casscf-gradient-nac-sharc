"""Bounded orbital inverse as an inexact preconditioner, never a certificate."""
import time
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres


def bounded_inverse(matvec, diagonal, *, rtol=.02, krylov_dim=24, cycles=1):
    diagonal=np.asarray(diagonal,dtype=float)
    if diagonal.ndim!=1 or not np.isfinite(diagonal).all():
        raise ValueError('Finite one-dimensional orbital diagonal required')
    if not np.isfinite(rtol) or not 0<rtol<1:
        raise ValueError('Orbital relative tolerance must lie in(0,1)')
    for name,value in [('krylov_dim',krylov_dim),('cycles',cycles)]:
        if isinstance(value,bool) or int(value)!=value or value<1:
            raise ValueError(name+' must be a positive integer')
    n=len(diagonal);restart=min(n,int(krylov_dim))
    floor=1e-8*max(1.,float(np.max(abs(diagonal))) if n else 1.)
    signs=np.where(diagonal<0.,-1.,1.)
    safe=np.where(abs(diagonal)<floor,signs*floor,diagonal)
    stats=dict(orbital_dim=n,krylov_dim=restart,cycles=int(cycles),rtol=float(rtol),
        diagonal_floor=floor,calls=0,matvecs=0,inner_iterations=0,nonconverged_calls=0,
        worst_fresh_relative=0.,wall_s=0.,dense_matrix_constructed=False,
        dense_matrix_bytes_avoided=int(n*n*8),
        scope='Inexact orbital preconditioner only; outer full response determines acceptance')
    def checked(x):
        y=np.asarray(matvec(x),dtype=float)
        if y.shape!=(n,) or not np.isfinite(y).all():
            raise ValueError('Malformed or nonfinite orbital product')
        stats['matvecs']+=1
        return y
    A=LinearOperator((n,n),matvec=checked,dtype=float)
    M=LinearOperator((n,n),matvec=lambda x:x/safe,dtype=float)
    def solve(rhs):
        tick=time.monotonic();rhs=np.asarray(rhs,dtype=float)
        if rhs.shape!=(n,) or not np.isfinite(rhs).all():
            raise ValueError('Malformed or nonfinite orbital RHS')
        norm=float(np.linalg.norm(rhs))
        if not np.isfinite(norm):raise ValueError('Nonfinite orbital RHS norm')
        stats['calls']+=1
        if norm==0.:
            stats['wall_s']+=time.monotonic()-tick
            return np.zeros_like(rhs)
        def iteration(_):stats['inner_iterations']+=1
        # Normalize before the solve so the inner budget is not amplitude dependent.
        x,info=gmres(A,rhs/norm,M=M,rtol=rtol,atol=0.,restart=restart,
                     maxiter=int(cycles),callback=iteration,callback_type='pr_norm')
        if info<0 or not np.isfinite(x).all():
            raise RuntimeError('Invalid orbital GMRES iterate')
        fresh=float(np.linalg.norm(rhs/norm-checked(x)))
        stats['worst_fresh_relative']=max(stats['worst_fresh_relative'],fresh)
        stats['nonconverged_calls']+=int(info!=0)
        stats['wall_s']+=time.monotonic()-tick
        answer=x*norm
        if not np.isfinite(answer).all():raise RuntimeError('Nonfinite rescaled orbital inverse')
        return answer  # A finite incomplete inverse is allowed only as a preconditioner.
    return solve,stats


def orbital_inverse(obj, *, rtol=.02, krylov_dim=24, cycles=1):
    from pyscf.mcscf.mc1step import gen_g_hop
    tick=time.monotonic();cache=obj._build_eris_cache()
    parts=gen_g_hop(obj.mc,obj.mo_coeff,np.eye(obj.nmo),
                   cache['casdm1_avg'],cache['casdm2_avg'],cache['eris'])
    # The coupled Newton-CASSCF/response convention has twice the
    # mc1step orbital diagonal (see newton_casscf.hdiag_all).
    diagonal=2.*np.asarray(parts[3],dtype=float)
    del parts  # Do not retain a second full RDM/integral closure just for its diagonal.
    pack,unpack=obj.mc.pack_uniq_var,obj.mc.unpack_uniq_var
    def action(x):
        return pack(obj._canonical_kappa(obj.H_OO_apply(unpack(x))))
    inverse,stats=bounded_inverse(action,diagonal,rtol=rtol,krylov_dim=krylov_dim,cycles=cycles)
    stats['setup_wall_s']=time.monotonic()-tick
    stats['diagonal_source']='PySCF mc1step with MPS-derived SA RDMs'
    def orbital(k):return obj._canonical_kappa(unpack(inverse(pack(k))))
    return orbital,stats,diagonal

