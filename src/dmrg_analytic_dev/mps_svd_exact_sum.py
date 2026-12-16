"""Untruncated native SU2 sum, normalized before any variational compression.

This operates on supplied MPSs only. It does not improve their Hamiltonian/RHS
construction, certify response convergence, or change any physical threshold.
The caller owns integration with the coupled orbital/CI response metric.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
from pathlib import Path
import math
import numpy as np
from mps_svd_sum_guards import (require_consistent_bonds,require_shared_bond_dimensions,
    has_exact_zero_site,_sum_storage_bytes)

@dataclass
class ExactNativeSum:
    state: object | None
    norm: float
    exact_zero: bool
    metadata: dict

def _stable_center_norm(tensor):
    scale=max((float(np.max(np.abs(b.reduced),initial=0)) for b in tensor.blocks),default=0.)
    if scale==0.:
        return 0.
    # Squaring the original small center can underflow. Scale before summing.
    norm=scale*math.sqrt(math.fsum(float(np.vdot(b.reduced/scale,b.reduced/scale).real)
                                for b in tensor.blocks))
    if not math.isfinite(norm) or norm<=0.:
        raise FloatingPointError('Nonzero finite center produced an invalid norm')
    return norm

def exact_tensor_sum(terms,*,max_storage_bytes=2**30):
    """Return (unit-center tensor MPS or None, original norm, metadata)."""
    if not terms or max_storage_bytes<=0:
        raise ValueError('Nonempty finite terms and positive storage cap required')
    if any(not np.isfinite(c) for c,_ in terms):
        raise ValueError('Coefficients must be finite')
    sites=terms[0][1].n_sites
    if sites<2 or any(s.n_sites!=sites for _,s in terms):
        raise ValueError('Matching MPS site counts >=2 required')
    for _,s in terms:
        if any(t is None for t in s.tensors):raise ValueError('One-site tensors required')
        if any(not np.isrealobj(b.reduced) or not np.isfinite(b.reduced).all()
               for t in s.tensors for b in t.blocks):raise ValueError('Finite real tensors required')
        require_shared_bond_dimensions(s)
    active=[(float(c),s) for c,s in terms if c!=0. and not has_exact_zero_site(s)]
    omitted=len(terms)-len(active)
    meta=dict(exact_zero_operands=omitted,truncated=False,variational_compression=False,
              normalization_before_compression=True,determinant_expansion=False)
    if not active:return None,0.,dict(meta,direct_sum_tensor_bytes=0,exact_zero=True)
    for _,s in active:require_consistent_bonds(s)
    storage=_sum_storage_bytes([s for _,s in active])
    if storage>max_storage_bytes:
        raise MemoryError(f'Exact direct sum needs {storage} bytes, cap {max_storage_bytes}')
    total=active[0][0]*active[0][1].deep_copy()
    for c,s in active[1:]:total=total+c*s
    require_consistent_bonds(total)
    total.canonicalize(0)
    require_consistent_bonds(total)
    norm=_stable_center_norm(total.tensors[0])
    if norm==0.:
        # This branch requires literal zero entries, not a small computed norm.
        assert all(np.count_nonzero(b.reduced)==0 for b in total.tensors[0].blocks)
        return None,0.,dict(meta,direct_sum_tensor_bytes=storage,exact_zero=True)
    for block in total.tensors[0].blocks:block.reduced=block.reduced/norm
    return total,norm,dict(meta,direct_sum_tensor_bytes=storage,exact_zero=False,
                          normalized_center_norm=_stable_center_norm(total.tensors[0]))

def _boundary(state):
    return tuple(tuple((d.quanta[i],int(d.n_states[i])) for i in range(d.n))
                 for d in (state.info.left_dims_fci[0],state.info.right_dims_fci[-1]))

def _basis(state):
    return [Counter({b.quanta[i]:int(b.n_states[i]) for i in range(b.n)})
            for b in state.info.basis]

def _strip_trivial_right_boundary(tensors,vacuum):
    """Remove only the literal one-dimensional vacuum leg of a right-S import.

    from_block2 returns that endpoint as rank three; to_block2 requires the
    equivalent rank-two endpoint. No entries or coupling labels are changed.
    """
    for block in tensors.tensors[-1].blocks:
        if len(block.q_labels)==3:
            if block.q_labels[-1]!=vacuum or block.reduced.shape[-1]!=1:
                raise ValueError('Nontrivial right boundary cannot be removed')
            block.q_labels=block.q_labels[:-1]
            block.reduced=block.reduced[...,0].copy()
        elif len(block.q_labels)!=2:
            raise ValueError('Malformed right endpoint tensor')

def build_exact_native_sum(obj,terms,*,tag,required_dot,reference_roots=None,
                           max_storage_bytes=2**30,validate_import=True,
                           return_state=True):
    """Build a unit-norm native sum and return its original uncompressed norm.

    ``obj`` supplies the audited driver/frame/copy/tag/overlap methods. All
    source states stay untouched. ``required_dot`` must match every supplied
    reference projector. For an exact zero, state=None and no normalization is
    attempted. With return_state=False the identical exact norm is returned
    without exporting a native state; exact_zero still distinguishes zero.
    No addition/multiply fit is called by this function.
    """
    from pyblock2.algebra.io import MPSTools
    if not terms:raise ValueError('Nonempty native terms required')
    if required_dot not in (1,2):raise ValueError('Output dot must be explicitly1 or2')
    if not isinstance(tag,str) or not tag or '/' in tag or '\\' in tag:raise ValueError('Safe unique output tag required')
    refs=list(reference_roots if reference_roots is not None else getattr(obj,'_state_mps',[]))
    if not refs or any(int(r.dot)!=required_dot for r in refs):
        raise ValueError('Output dot must match every reference projector')
    first=terms[0][1];target,vacuum,sites=first.info.target,first.info.vacuum,int(first.n_sites)
    embedding=_boundary(first);basis=_basis(first)
    if (target.twos!=0 or embedding!=(((vacuum,1),),((vacuum,1),))):
        raise ValueError('This frozen variant supports singlets with trivial boundary embedding only')
    if any(str(s.info.tag)==tag for _,s in terms):raise ValueError('Output tag aliases a source')
    for c,s in terms:
        if not np.isfinite(c):raise ValueError('Coefficients must be finite')
        if (s.info.target!=target or s.info.vacuum!=vacuum or int(s.n_sites)!=sites
                or _boundary(s)!=embedding or _basis(s)!=basis):
            raise ValueError('Native targets, embeddings, physical bases or site counts differ')
    if any(r.info.target!=target or _boundary(r)!=embedding for r in refs):
        raise ValueError('Reference projector sector differs from sum operands')
    converted=[];checks=[]
    with obj._use_su2_frame():
        driver=obj._driver_su2
        if (Path(driver.scratch)/(tag+'-mps_info.bin')).exists():
            raise ValueError('Output tag already exists in native scratch')
        for c,s in terms:
            private=obj._copy_mps(s,tag=obj._new_tag('EXACT-IMPORT'))
            private,_=driver.adjust_mps(private,dot=1)
            driver.align_mps_center(private,sites-1)
            if private.canonical_form[-1]=='K':
                private.flip_fused_form(sites-1,None,driver.prule);private.save_data()
            if int(private.dot)!=1 or int(private.center)!=sites-1 or private.canonical_form[-1]!='S':
                raise ValueError('Import requires a right-S one-site center')
            if validate_import:
                values=[obj._mps_overlap(s,s),obj._mps_overlap(private,private),
                        obj._mps_overlap(s,private),obj._mps_overlap(private,s)]
                if not all(np.isclose(values[0],v,rtol=1e-8,atol=1e-20) for v in values[1:]):
                    raise ValueError('Private import changed the native state')
                checks.append([float(v) for v in values])
            imported=MPSTools.from_block2(private)
            _strip_trivial_right_boundary(imported,vacuum)
            converted.append((float(c),imported))
        tensors,norm,meta=exact_tensor_sum(converted,max_storage_bytes=max_storage_bytes)
        meta.update(required_dot=required_dot,n_sites=sites,import_native_checks=checks,
                    state_requested=bool(return_state),
                    target=str(target),boundary=[[str(q) for q,_ in d] for d in embedding])
        if tensors is None:return ExactNativeSum(None,0.,True,meta)
        left=first.info.left_dims_fci[0]
        if left.n!=1 or int(left.n_states[0])!=1:
            raise ValueError('A single one-dimensional left embedding is required')
        if not return_state:return ExactNativeSum(None,norm,False,meta)
        out=MPSTools.to_block2(tensors,[Counter(b) for b in basis],center=0,tag=tag,left_vacuum=left.quanta[0])
        out,_=driver.adjust_mps(out,dot=required_dot)
        out.save_data();out.info.load_mutable()
        out.info.save_data(str(Path(driver.scratch)/(tag+'-mps_info.bin')))
        if (int(out.dot)!=required_dot or out.info.target!=target or _boundary(out)!=embedding
                or _basis(out)!=basis):
            raise ValueError('Export changed dot, target, embedding or physical basis')
        norm2=float(obj._mps_overlap(out,out))
        if not np.isfinite(norm2) or abs(norm2-1.)>1e-8:
            raise ValueError(f'Exported normalized native MPS has norm squared {norm2}')
        meta.update(export_native_norm_squared=norm2,output_center=int(out.center),output_dot=int(out.dot),
                    output_canonical_form=str(out.canonical_form),output_bond_dim=int(out.info.bond_dim))
        return ExactNativeSum(out,norm,False,meta)
