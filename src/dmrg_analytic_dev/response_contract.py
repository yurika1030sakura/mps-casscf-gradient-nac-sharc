"""Numerical construction settings that must agree for a strict restart."""


def operator_contract(obj):
    contract = dict(schema='mps_response_operator_v1',
        response_M=int(getattr(obj, '_m_compress', 0)),
        fit_rank_policy=getattr(obj, '_mps_fit_rank_policy', 'input'),
        fit_sweeps=int(getattr(obj, '_mps_fit_sweeps', 10)),
        fit_tol=float(getattr(obj, '_mps_fit_tol', 1e-10)),
        fit_cutoff=float(getattr(obj, '_mps_fit_cutoff', 0.)),
        reference_residual_mode=getattr(obj, '_reference_residual_mode', 'difference'),
        reference_residual_fit=getattr(obj, '_reference_residual_fit', 'legacy'),
        reference_residual_svd_sweeps=int(getattr(obj, '_reference_residual_svd_sweeps', 20)),
        reference_residual_svd_tol=float(getattr(obj, '_reference_residual_svd_tol', 1e-18)),
        certificate_norm_mode=getattr(obj, '_certificate_norm_mode', 'fitted'))
    method = str(getattr(obj, '_mps_addition_method', 'native')).strip().lower()
    if method not in {'native', 'svd_round'}:
        raise ValueError('Unknown MPS addition method in response contract')
    # Native contracts retain their historical fields and insertion order.
    if method != 'native':
        contract['mps_addition_method'] = method
        contract['mps_addition_algorithm'] = 'direct_sum_qr_verified_svd_v3'
    return contract


def require_same_contract(obj, stored_certificate):
    expected = operator_contract(obj)
    stored = stored_certificate.get('extra', {}).get('operator_contract')
    if stored is None:
        if ('mps_addition_method' in expected
                or expected['reference_residual_fit'] != 'legacy'):
            raise ValueError('Archive lacks the new operator contract; explicit recertification migration required')
        # Historical archives retain their original numerical identity test.
        return
    if stored != expected:
        raise ValueError('Response operator contract changed; explicit recertification migration required')
