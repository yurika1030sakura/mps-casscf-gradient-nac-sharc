"""Diagnostic MPS combination norm without a fitted subtraction.

Uses block2's published block-sparse direct-sum algebra followed by QR
canonicalization, without a bond cutoff. This measures the sum of the supplied
MPSs only: it does not certify earlier MPO applications or a nuclear derivative.
No global determinant array is formed. Native inputs are copied before use.
"""
from collections import Counter
import math
import numpy as np


def require_consistent_bonds(state):
    # Python tensor contractions may silently drop sectors without a partner.
    # Reject both missing sectors and inconsistent adjacent block dimensions.
    for i in range(state.n_sites - 1):
        left, right = {}, {}
        for block in state.tensors[i].blocks:
            left.setdefault(block.q_labels[-1], set()).add(int(block.reduced.shape[-1]))
        for block in state.tensors[i + 1].blocks:
            right.setdefault(block.q_labels[0], set()).add(int(block.reduced.shape[0]))
        if set(left) != set(right) or any(left[q] != right[q] or len(left[q]) != 1 for q in left):
            raise ValueError(f'Inconsistent imported MPS bond sectors/dimensions at bond {i}')


def _sum_storage_bytes(states):
    """Storage of the block-diagonal sum before allocating its tensors."""
    bonds = [s.get_bond_dims() for s in states]
    joined = [sum((b[i] for b in bonds), Counter())
              for i in range(states[0].n_sites - 1)]
    total = 0
    for i in range(states[0].n_sites):
        shapes = {}
        for s in states:
            for b in s.tensors[i].blocks:
                shape = list(b.reduced.shape)
                if i:
                    shape[0] = joined[i-1][b.q_labels[0]]
                if i != s.n_sites - 1:
                    shape[-1] = joined[i][b.q_labels[-1]]
                shapes[b.q_labels] = (shape, b.reduced.dtype.itemsize)
        total += sum(math.prod(shape) * size for shape, size in shapes.values())
    return total


def tensor_sum_norm(terms, *, max_storage_bytes=2**30):
    """Direct sum of real, one-site block tensors; QR, then center norm.

    max_storage_bytes bounds the largest explicit sum, not total process RAM.
    Callers must separately allow room for source copies and LAPACK workspaces.
    """
    if not terms or max_storage_bytes <= 0:
        raise ValueError('Nonempty terms and positive storage budget required')
    if any(not np.isfinite(c) for c, _ in terms):
        raise ValueError('Coefficients must be finite')
    states = [s for _, s in terms]
    sites = states[0].n_sites
    if sites < 2 or any(s.n_sites != sites for s in states):
        raise ValueError('At least two sites and identical site counts required')
    for s in states:
        if any(t is None for t in s.tensors):
            raise ValueError('One-site tensors required')
        for t in s.tensors:
            if any(not np.isrealobj(b.reduced) or not np.isfinite(b.reduced).all()
                   for b in t.blocks):
                raise ValueError('Only finite real tensors are supported')
    for state in states:
        require_consistent_bonds(state)
    storage = _sum_storage_bytes(states)
    if storage > max_storage_bytes:
        raise MemoryError(f'Direct sum needs {storage} tensor bytes, budget {max_storage_bytes}')
    # Deep copies matter: scalar multiplication shares later site tensors.
    total = terms[0][0] * states[0].deep_copy()
    for coefficient, state in terms[1:]:
        total = total + coefficient * state
    require_consistent_bonds(total)
    total.canonicalize(0)
    require_consistent_bonds(total)
    norm = float(np.sqrt(sum(float(np.vdot(b.reduced, b.reduced).real)
                             for b in total.tensors[0].blocks)))
    if not np.isfinite(norm):
        raise FloatingPointError('Nonfinite direct-sum norm')
    return dict(norm=norm, direct_sum_tensor_bytes=storage,
                truncated=False, determinant_expansion=False,
                scope='Norm of supplied real MPS combination only; not an operator or derivative error bound')


def native_sum_norm(obj, terms, *, max_storage_bytes=2**30):
    """Copy native MPS inputs and adapt their tensors for the read-only audit."""
    from pyblock2.algebra.io import MPSTools
    if not terms:
        raise ValueError('Nonempty terms required')
    converted = []
    target = terms[0][1].info.target
    sites = terms[0][1].n_sites
    vacuum = terms[0][1].info.vacuum
    def boundaries(state):
        # SU2 singlet embedding can give different physical spins the same
        # target and generic vacuum. The boundary sector carries that spin.
        return tuple(tuple((dim.quanta[i], int(dim.n_states[i]))
                           for i in range(dim.n))
                     for dim in (state.info.left_dims_fci[0], state.info.right_dims_fci[-1]))
    embedding = boundaries(terms[0][1])
    for _, state in terms:
        if (state.info.target != target or state.info.vacuum != vacuum
                or state.n_sites != sites or boundaries(state) != embedding):
            raise ValueError('MPS quantum sectors, embeddings or sites differ')
    with obj._use_su2_frame():
        for coefficient, state in terms:
            copied = obj._copy_mps(state, tag=obj._new_tag('DIRECT-SUM-AUDIT'))
            copied, _ = obj._driver_su2.adjust_mps(copied, dot=1)
            # Reduced SU2 tensors at different native centers are not expressed
            # in one common coupling convention. Plain tensor addition of those
            # imports can make identical states appear orthogonal. Recenter
            # private copies natively before importing; do not cap the bond rank.
            obj._driver_su2.align_mps_center(copied, sites - 1)
            # Isolated candidate: a right-boundary K center is not the same
            # tensor fusion convention as a right-boundary S center. Merely
            # aligning an already-right-centered K MPS is a no-op. Normalize
            # the private tensor representation; never rescale its wavefunction.
            if copied.canonical_form[sites - 1] == 'K':
                copied.flip_fused_form(sites - 1, None, obj._driver_su2.prule)
                copied.save_data()
            if copied.center != sites - 1 or copied.canonical_form[sites - 1] != 'S':
                raise ValueError('Direct-sum import requires a right S fused center')
            identity = obj._driver_su2.get_identity_mpo()
            def ov(a, b):
                aa = obj._copy_mps(a, tag=obj._new_tag('NORM-ID-A'))
                bb = obj._copy_mps(b, tag=obj._new_tag('NORM-ID-B'))
                aa, _ = obj._driver_su2.adjust_mps(aa, dot=1)
                bb, _ = obj._driver_su2.adjust_mps(bb, dot=1)
                return float(obj._driver_su2.expectation(aa, identity, bb, iprint=0))
            old_norm, new_norm, cross = ov(state, state), ov(copied, copied), ov(state, copied)
            reverse_cross = ov(copied, state)
            if not (np.isclose(old_norm, new_norm, rtol=1e-8, atol=1e-20)
                    and np.isclose(old_norm, cross, rtol=1e-8, atol=1e-20)
                    and np.isclose(old_norm, reverse_cross, rtol=1e-8, atol=1e-20)):
                raise ValueError('Private fused-form conversion changed the native state')
            converted.append((coefficient, MPSTools.from_block2(copied)))
    return tensor_sum_norm(converted, max_storage_bytes=max_storage_bytes)
