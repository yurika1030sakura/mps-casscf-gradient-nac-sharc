"""Isolated fixed-rank QR/SVD rounding of exact sums; no engine integration.

Only finite real one-site tensor networks are supported. Native conversion is
restricted to the separately checked trivial SU2 singlet embedding. Every
rounding keeps the requested response rank and uses singular-value cutoff zero.
The normalized direct sum is rounded in one left-to-right SVD sweep, after the
right-to-left QR performed by exact_tensor_sum. No variational fit is invoked.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import math
import hashlib
import inspect
import sys
import time
import numpy as np

from mps_svd_exact_sum import (exact_tensor_sum, _stable_center_norm,
    _boundary, _basis, _strip_trivial_right_boundary)
from mps_svd_sum_guards import require_consistent_bonds, require_shared_bond_dimensions, _sum_storage_bytes


_VENDOR_SOURCE_PINS = {'algebra/core.py': 'bdc10c84ebc9d047d826b7884ae8f40a9130b91aeae31db115016d7e233552f9', 'algebra/io.py': 'f5877fddc912554604b94dc496ab20747a0f92795e7178df7e43fc337895ebb7', 'driver/core.py': 'ea77d137d625794783bdfcd75d7e16c2f245bd4222bd5407b2e60c418b3db545'}
_VENDOR_CHECKED = False


def _validate_vendor_source():
    global _VENDOR_CHECKED
    if _VENDOR_CHECKED:
        return
    import pyblock2.algebra.core as algebra_core
    import pyblock2.algebra.io as algebra_io
    import pyblock2.driver.core as driver_core
    for name, module in [('algebra/core.py', algebra_core), ('algebra/io.py', algebra_io), ('driver/core.py', driver_core)]:
        source = Path(inspect.getsourcefile(module))
        if hashlib.sha256(source.read_bytes()).hexdigest() != _VENDOR_SOURCE_PINS[name]:
            raise RuntimeError('SVD addition requires the qualified block2 0.5.3 source: ' + name)
    _VENDOR_CHECKED = True


def clone(state):
    """Own ndarray storage; upstream deep_copy shares the reduced arrays."""
    from pyblock2.algebra.core import MPS, Tensor, SubTensor
    return MPS([Tensor([SubTensor(b.q_labels, b.reduced.copy())
                        for b in t.blocks]) for t in state.tensors])


def tensor_bytes(state):
    return sum(b.reduced.nbytes for t in state.tensors for b in t.blocks)


def max_bond(state):
    return max((sum(d.values()) for d in state.get_bond_dims()), default=1)


def _require_local_bond(state, site):
    left = state.tensors[site].get_state_info(-1)
    right = state.tensors[site+1].get_state_info(0)
    if left != right:
        raise ValueError('SVD propagation changed incompatible dimensions at bond '+str(site))


def _compact_known_truncation_support(state):
    """Remove only blocks with no complete boundary-to-boundary path.

    Call only on an owned, initially fully validated tensor network after a
    known SVD sweep. No amplitudes are examined, thresholded, or rescaled.
    Imports still require every bond sector/dimension to match exactly.
    """
    before = sum(len(t.blocks) for t in state.tensors)
    # Forward reachability from the left boundary.
    for i in range(state.n_sites-1):
        reachable = {b.q_labels[-1] for b in state.tensors[i].blocks}
        state.tensors[i+1].blocks = [b for b in state.tensors[i+1].blocks
                                    if b.q_labels[0] in reachable]
    # Backward reachability from the right boundary. The forward pass means
    # every retained right-connected block already has a left-boundary path.
    for i in range(state.n_sites-2, -1, -1):
        reachable = {b.q_labels[0] for b in state.tensors[i+1].blocks}
        state.tensors[i].blocks = [b for b in state.tensors[i].blocks
                                  if b.q_labels[-1] in reachable]
    if any(not t.blocks for t in state.tensors):
        raise FloatingPointError('Fixed-rank SVD lost all boundary-connected support')
    require_consistent_bonds(state)
    return before - sum(len(t.blocks) for t in state.tensors)


@dataclass
class RoundedSum:
    state: object | None
    exact_sum_norm: float
    exact_zero: bool
    metadata: dict


def round_tensor_sum(terms, *, max_bond_dimension, max_storage_bytes=2**27,
                     measure_error=True, diagnostic_dir=None):
    """Fixed-M one-pass rounding, preserving amplitude and all nonzero terms.

    Error diagnostics are outside the timed production primitive. The root-sum
    of local discarded norms bounds exact-arithmetic TT rounding error after
    canonical QR; it is not a floating-point or response-convergence certificate.
    A separate untruncated subtraction records the actual supplied-state error.
    """
    if not isinstance(max_bond_dimension, int) or max_bond_dimension < 1:
        raise ValueError('A positive integer response rank is required')
    if len(terms) != 2:
        raise ValueError('This bounded prototype supports exactly two terms')
    tick = time.perf_counter()
    unit, norm, exact_meta = exact_tensor_sum(terms, max_storage_bytes=max_storage_bytes)
    qr_s = time.perf_counter() - tick
    meta = dict(algorithm='exact direct sum, right-to-left QR, one left-to-right SVD',
                algorithm_version='direct_sum_qr_verified_svd_v3',
                max_bond_dimension=max_bond_dimension, singular_value_cutoff=0.,
                native_addition_calls=0, native_multiply_calls=0,
                exact_sum=exact_meta, exact_sum_QR_wall_s=qr_s,
                variational_fitting=False, response_qualified=False)
    if unit is None:
        return RoundedSum(None, 0., True, dict(meta, rounding_wall_s=0.))
    original = clone(unit) if measure_error else None
    pre_bytes = tensor_bytes(unit)
    per_bond = []
    svd_fallbacks = []
    from checked_sector_svd import left_compress_checked
    tick = time.perf_counter()
    for site in range(unit.n_sites - 1):
        left, right, discarded, checks = left_compress_checked(unit.tensors[site],
            k=max_bond_dimension, site=site, diagnostic_dir=diagnostic_dir)
        svd_fallbacks.extend(checks)
        unit.tensors[site] = left
        unit.tensors[site + 1].left_multiply(right)
        # Truncating a whole sector can temporarily leave an untouched neighbor
        # without a partner. Shared dimensions and this completed local bond
        # must agree; full support consistency is checked after propagation.
        require_shared_bond_dimensions(unit)
        _require_local_bond(unit, site)
        rank = sum(unit.get_bond_dims()[site].values())
        if rank > max_bond_dimension:
            raise AssertionError('SVD returned a bond above the fixed response cap')
        per_bond.append(dict(bond=site, retained_rank=int(rank),
                             discarded_norm_unit=float(discarded)))
    removed = _compact_known_truncation_support(unit)
    if removed:
        # Exact support compaction can remove rows from earlier isometries.
        # Restore canonical form without any extra rank/precision truncation.
        unit.canonicalize(unit.n_sites-1)
    require_consistent_bonds(unit)
    svd_s = time.perf_counter() - tick
    unit_norm = _stable_center_norm(unit.tensors[-1])
    bound = math.sqrt(math.fsum(x['discarded_norm_unit']**2 for x in per_bond))
    meta.update(rounding_wall_s=svd_s, per_bond=per_bond, svd_fallbacks=svd_fallbacks,
                support_blocks_removed=removed,
                discarded_root_sum_square_unit=bound,
                discarded_root_sum_square_original_scale=norm*bound,
                error_bound_scope='Exact-arithmetic TT bound only; excludes floating-point and input-construction errors',
                input_max_bond=max(max_bond(s) for _, s in terms),
                direct_sum_max_bond_bound=sum(max_bond(s) for _, s in terms),
                output_max_bond=int(max_bond(unit)),
                QR_canonical_tensor_bytes=pre_bytes,
                rounded_tensor_bytes=tensor_bytes(unit),
                rounded_norm_original_scale=norm*unit_norm)
    if measure_error:
        tick = time.perf_counter()
        _, error, _ = exact_tensor_sum([(1., unit), (-1., original)],
                                       max_storage_bytes=max_storage_bytes)
        meta.update(untruncated_difference_norm_unit=error,
                    untruncated_difference_norm_original_scale=norm*error,
                    independent_error_measurement_wall_s=time.perf_counter()-tick)
    # Preserve the amplitude lost by legitimate fixed-rank truncation. Do not
    # renormalize the rounded result or force its norm to that of the exact sum.
    for block in unit.tensors[0].blocks:
        block.reduced = block.reduced * norm
    return RoundedSum(unit, norm, False, meta)


def import_native_private(obj, state):
    """Use the exact-sum lane's proven right-S/rank-two-boundary convention."""
    from pyblock2.algebra.io import MPSTools
    import block2
    if not isinstance(state.info.target, block2.SU2):
        raise ValueError('Only real double-precision SU2 MPSs are supported')
    vacuum = state.info.vacuum
    expected = (((vacuum, 1),), ((vacuum, 1),))
    if int(state.info.target.twos) != 0 or _boundary(state) != expected:
        raise ValueError('Only trivial SU2 singlet embedding is supported')
    driver = obj._driver_su2
    private = obj._copy_mps(state, obj._new_tag('ROUND-IMPORT'))
    private, _ = driver.adjust_mps(private, dot=1)
    driver.align_mps_center(private, private.n_sites - 1)
    if private.canonical_form[-1] == 'K':
        private.flip_fused_form(private.n_sites - 1, None, driver.prule)
        private.save_data()
    if int(private.dot) != 1 or int(private.center) != private.n_sites - 1 or private.canonical_form[-1] != 'S':
        raise ValueError('Private native import failed the canonical layout guard')
    out = MPSTools.from_block2(private)
    _strip_trivial_right_boundary(out, vacuum)
    if any(b.reduced.dtype != np.float64 for t in out.tensors for b in t.blocks):
        raise ValueError('Only real double-precision SU2 MPSs are supported')
    require_consistent_bonds(out)
    return out


def round_native_sum(obj, terms, *, tag, required_dot, max_bond_dimension,
                     max_storage_bytes=2**27, measure_error=True):
    """Standalone native-to-native operation; never installs a method hook."""
    from pyblock2.algebra.io import MPSTools
    _validate_vendor_source()
    if required_dot not in (1, 2) or len(terms) != 2:
        raise ValueError('Two inputs and explicit required dot 1 or 2 are required')
    first = terms[0][1]
    target, boundary, basis = first.info.target, _boundary(first), _basis(first)
    if any(s.info.target != target or _boundary(s) != boundary or _basis(s) != basis
           or int(s.n_sites) != int(first.n_sites) for _, s in terms):
        raise ValueError('Native sectors, embeddings, bases and sites must match')
    if not tag or '/' in tag or any(str(s.info.tag) == tag for _, s in terms):
        raise ValueError('A fresh safe output tag is required')
    with obj._use_su2_frame():
        driver = obj._driver_su2
        if (Path(driver.scratch)/(tag+'-mps_info.bin')).exists():
            raise ValueError('Output tag already exists')
        tick = time.perf_counter()
        imported = [(float(c), import_native_private(obj, s)) for c, s in terms]
        import_s = time.perf_counter() - tick
        answer = round_tensor_sum(imported, max_bond_dimension=max_bond_dimension,
            diagnostic_dir=getattr(obj,'_svd_diagnostic_dir',None),
            max_storage_bytes=max_storage_bytes, measure_error=measure_error)
        answer.metadata['native_import_wall_s'] = import_s
        if answer.exact_zero:
            return answer
        tick = time.perf_counter()
        out = MPSTools.to_block2(answer.state, [Counter(b) for b in basis],
            center=0, tag=tag, left_vacuum=first.info.vacuum)
        out, _ = driver.adjust_mps(out, dot=required_dot)
        out.save_data()
        out.info.load_mutable()
        out.info.save_data(str(Path(driver.scratch)/(tag+'-mps_info.bin')))
        if int(out.dot) != required_dot or out.info.target != target or _boundary(out) != boundary or _basis(out) != basis:
            raise ValueError('Native export changed the sector, basis, boundary or layout')
        answer.metadata.update(native_export_wall_s=time.perf_counter()-tick,
            output_dot=int(out.dot), output_native_bond_dim=int(out.info.bond_dim))
        answer.state = out
        return answer
