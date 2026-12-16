"""Finite-input SVD with captured failures and a verified LAPACK fallback.

The ordinary NumPy decomposition is unchanged. A finite matrix for which it
fails is scaled and decomposed with gesvd, then independently reconstructed.
No singular values are removed or regularized here.
"""
from pathlib import Path
from itertools import accumulate
import hashlib,json,time,uuid
import numpy as np

primary_svd = np.linalg.svd


def _capture(matrix,context,directory,error):
    record=dict(context,shape=list(matrix.shape),dtype=str(matrix.dtype),
        finite=bool(np.isfinite(matrix).all()),error=repr(error),numpy_version=np.__version__)
    if directory is None:return record
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    stem=directory/('svd_failure_'+uuid.uuid4().hex)
    path=stem.with_suffix('.npz')
    with path.open('xb') as handle:np.savez_compressed(handle,matrix=matrix)
    record.update(matrix_path=str(path),matrix_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    stem.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
    return record


def checked_svd(matrix,*,context=None,diagnostic_dir=None):
    a=np.asarray(matrix);context={} if context is None else context
    if a.ndim!=2 or not np.isrealobj(a) or a.dtype.kind not in 'fiu':
        raise ValueError('Sector SVD requires a real numerical matrix')
    if not np.isfinite(a).all():
        captured=_capture(a,context,diagnostic_dir,FloatingPointError('Nonfinite sector matrix'))
        raise FloatingPointError('Nonfinite SVD input; no fallback: '+str(captured.get('matrix_path')))
    try:
        u,s,vh=primary_svd(a,full_matrices=False)
        if not all(np.isfinite(x).all() for x in (u,s,vh)):
            raise np.linalg.LinAlgError('Primary SVD returned nonfinite factors')
        return u,s,vh,{'fallback':False}
    except np.linalg.LinAlgError as exc:
        captured=_capture(a,context,diagnostic_dir,exc)
    from scipy.linalg import svd
    import scipy
    scale=float(np.max(np.abs(a),initial=0.))
    scaled=a/scale if scale else a.astype(float,copy=True)
    tick=time.perf_counter()
    try:
        u,unit_s,vh=svd(scaled,full_matrices=False,lapack_driver='gesvd',
                        check_finite=True,overwrite_a=False)
        if not all(np.isfinite(x).all() for x in (u,unit_s,vh)):
            raise FloatingPointError('Fallback SVD returned nonfinite factors')
        k=min(a.shape)
        if u.shape!=(a.shape[0],k) or unit_s.shape!=(k,) or vh.shape!=(k,a.shape[1]):
            raise ValueError('Fallback SVD shape mismatch')
        denom=float(np.linalg.norm(scaled))
        reconstruction=float(np.linalg.norm((u*unit_s)@vh-scaled))/(denom if denom else 1.)
        left=float(np.max(np.abs(u.T@u-np.eye(k)),initial=0.))
        right=float(np.max(np.abs(vh@vh.T-np.eye(k)),initial=0.))
        if reconstruction>1e-11 or left>1e-10 or right>1e-10:
            raise ArithmeticError(f'Fallback factors failed reconstruction/orthogonality: {reconstruction}, {left}, {right}')
        s=unit_s*scale if scale else unit_s
        if not np.isfinite(s).all() or np.any(s<0):
            raise FloatingPointError('Invalid rescaled singular values')
        info=dict(fallback=True,driver='gesvd',scale=scale,relative_reconstruction_error=reconstruction,
                  left_orthogonality_error=left,right_orthogonality_error=right,
                  scipy_version=scipy.__version__,wall_s=time.perf_counter()-tick,
                  captured_primary_failure=captured)
        if diagnostic_dir is not None:
            path=Path(captured['matrix_path']).with_suffix('.fallback.json')
            path.write_text(json.dumps(info,indent=2)+'\n')
        return u,s,vh,info
    except Exception as exc:
        raise RuntimeError('Verified SVD fallback failed; original matrix retained at '
                           +str(captured.get('matrix_path'))) from exc


def left_compress_checked(tensor,*,k,site,diagnostic_dir=None):
    """Keep the pinned pyblock2 sector grouping and global rank truncation."""
    from pyblock2.algebra.core import Tensor,SubTensor
    collected={}
    for block in tensor.blocks:collected.setdefault(block.q_labels[-1],[]).append(block)
    singular,blocks_l,blocks_r,diagnostics=[],[],[],[]
    for label,blocks in collected.items():
        shapes=[np.prod(b.reduced.shape[:-1]) for b in blocks]
        mat=np.concatenate([b.reduced.reshape((shape,-1)) for shape,b in zip(shapes,blocks)],axis=0)
        u,s,vh,info=checked_svd(mat,context={'site':site,'right_sector':str(label)},diagnostic_dir=diagnostic_dir)
        singular.append(s);blocks_l.append(u);blocks_r.append(vh)
        if info['fallback']:diagnostics.append(info)
    kept,indices,error=tensor.truncate_singular_values(singular,k,0.)
    for i,index in enumerate(indices):
        if index is not None and len(index)!=len(singular[i]):
            blocks_l[i]=blocks_l[i][:,index];blocks_r[i]=blocks_r[i][index,:]
    right={};left=[]
    for i,(label,blocks) in enumerate(collected.items()):
        if kept[i] is not None:
            shapes=[np.prod(b.reduced.shape[:-1]) for b in blocks]
            pieces=np.split(blocks_l[i],list(accumulate(shapes[:-1])),axis=0)
            for q,b in zip(pieces,blocks):
                left.append(SubTensor(q_labels=b.q_labels,
                    reduced=q.reshape(b.reduced.shape[:-1]+(blocks_l[i].shape[1],))))
            right[label]=kept[i][:,None]*blocks_r[i]
    return Tensor(blocks=left),right,error,diagnostics
