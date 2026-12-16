"""Opt-in mixed orbital/CI defect built before any residual compression."""
import numpy as np


def stable_packed_norm(packed):
    """Euclidean norm without squaring the original orbital amplitudes."""
    values = np.asarray(packed, dtype=float)
    if not np.isfinite(values).all():
        raise FloatingPointError('Nonfinite packed orbital amplitudes')
    norm = float(np.hypot.reduce(np.abs(values).ravel(), initial=0.0))
    if not np.isfinite(norm):
        raise FloatingPointError('Packed orbital norm exceeds floating-point range')
    return norm


def stable_rhs_norm(obj, rhs, *, validate_import):
    """Retain the native norm in its safe range; audit extreme scales by QR.

    The range test only chooses a norm algorithm. It never drops a coefficient
    or changes a convergence threshold. At extreme scales the native overlap
    can underflow before its square root, so inspect untruncated private copies.
    """
    native_norm = float(rhs.norm())
    lower = 16.0 * np.sqrt(np.finfo(float).tiny)
    upper = np.sqrt(np.finfo(float).max) / 16.0
    if np.isfinite(native_norm) and lower <= native_norm <= upper:
        return native_norm, {'mode': 'native_overlap', 'extreme_scale_fallback': False}
    from exact_native_residual import build_exact_native_sum

    if len(rhs.ci_mps) != obj.nstates:
        raise ValueError('RHS CI slots must match the reference state count')
    orbital_norm = stable_packed_norm(obj.mc.pack_uniq_var(obj._canonical_kappa(rhs.kappa)))
    slots = []
    for index, state in enumerate(rhs.ci_mps):
        slots.append(build_exact_native_sum(
            obj, [(1.0, state)], tag=obj._new_tag(f'EXACT-RHS-NORM-{index}'),
            required_dot=int(obj._state_mps[index].dot), reference_roots=obj._state_mps,
            max_storage_bytes=obj._certificate_norm_max_bytes,
            validate_import=validate_import, return_state=False))
    components = np.asarray([orbital_norm] + [slot.norm for slot in slots], dtype=float)
    if not np.isfinite(components).all() or np.any(components < 0):
        raise FloatingPointError('Invalid uncompressed RHS norm')
    norm = float(np.hypot.reduce(components))
    if not np.isfinite(norm):
        raise FloatingPointError('RHS norm exceeds floating-point range')
    return norm, {'mode': 'untruncated_private_QR', 'extreme_scale_fallback': True,
                  'native_norm': native_norm if np.isfinite(native_norm) else None,
                  'orbital_norm': orbital_norm,
                  'ci_slots': [{'norm': slot.norm, **slot.metadata} for slot in slots]}


def exact_residual_direction(obj, rhs, image, *, return_vector, validate_import):
    from exact_native_residual import build_exact_native_sum
    from cp_dmrg_response_mps_krylov import MPSKrylovVector

    if len(rhs.ci_mps) != len(image.ci_mps) or len(rhs.ci_mps) != obj.nstates:
        raise ValueError('Residual CI slots must match the reference state count')
    kappa = obj._canonical_kappa(rhs.kappa - image.kappa)
    orbital_norm = stable_packed_norm(obj.mc.pack_uniq_var(kappa))
    slots = []
    for index, (b, a) in enumerate(zip(rhs.ci_mps, image.ci_mps)):
        reference = obj._state_mps[index]
        slot = build_exact_native_sum(
            obj, [(1.0, b), (-1.0, a)],
            tag=obj._new_tag(f'EXACT-DEFECT-{index}'),
            required_dot=int(reference.dot), reference_roots=obj._state_mps,
            max_storage_bytes=obj._certificate_norm_max_bytes,
            validate_import=validate_import, return_state=return_vector)
        slots.append(slot)
    components = np.asarray([orbital_norm] + [slot.norm for slot in slots], dtype=float)
    if not np.isfinite(components).all() or np.any(components < 0):
        raise FloatingPointError('Invalid uncompressed defect norm')
    norm = float(np.hypot.reduce(components))
    if not np.isfinite(norm):
        raise FloatingPointError('Uncompressed defect norm exceeds floating-point range')
    metadata = {
        'mode': 'direct_sum', 'fitted_residual_constructed': False,
        'fitted_residual_norm': None, 'orbital_residual_norm': orbital_norm,
        'ci_slots': [{'norm': slot.norm, **slot.metadata} for slot in slots],
        'direct_sum_max_tensor_bytes': obj._certificate_norm_max_bytes,
        'direction_mode': 'exact_normalized',
        'scope': 'Untruncated difference of supplied fitted RHS/operator images; no bound on their construction error.',
    }
    vector = None
    if return_vector:
        if norm == 0.0:
            vector = obj.zero_vector_mps('EXACT-DEFECT-ZERO')
        else:
            ci = []
            for index, slot in enumerate(slots):
                if slot.exact_zero:
                    ci.append(obj._zero_state_mps(index))
                else:
                    if slot.state is None or not slot.norm > 0:
                        raise ValueError('Nonzero exact defect has no normalized native state')
                    ci.append(obj._scale_mps(slot.state, slot.norm / norm,
                        obj._new_tag(f'EXACT-GLOBAL-UNIT-{index}')))
            vector = MPSKrylovVector(obj, kappa / norm, ci, label='EXACT-GLOBAL-UNIT')
            unit_norm = float(vector.norm())
            if not np.isfinite(unit_norm) or abs(unit_norm - 1.0) > 1e-8:
                raise ValueError('Exported mixed defect is not unit norm')
            metadata['mixed_native_unit_norm'] = unit_norm
    return norm, vector, metadata
