"""Load a terminal response archive as a guess for a freshly certified solve.

No source convergence flag is inherited. Partial/unqualified iterates are
allowed only after archival is complete and with the identical stored roots,
orbitals, perturbation and response cap. Live mutable MPS files are refused.
"""
from pathlib import Path
import hashlib
import json
import shutil
import tarfile

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ResponseArchiveMismatch(ValueError):
    """Archive is structurally readable but its numerical identity check failed.

    The vector is available only for explicit diagnostic inspection. Normal
    continuation still raises; this exception is not an acceptance override.
    """
    def __init__(self, evidence, vector):
        super().__init__('Archived response did not reproduce its measured residual')
        self.evidence = evidence
        self.vector = vector


def read_response_archive_for_recertification(obj, response_dir, scratch_dir, *, restoration,
                                             quantity, state, which='final'):
    """Read only structurally compatible tensors, WITHOUT numerical acceptance.

    Intended for explicitly versioned changes to the construction contract.
    The returned vector is an unqualified trial, not a resumable checkpoint.
    A migration must measure and export a new certificate, then pass a separate
    strict cold reload. This function never inherits the source pass flag.
    """
    if which not in {'initial', 'final'}:
        raise ValueError('Choose the initial or final archived iterate')
    source, scratch = Path(response_dir), Path(scratch_dir)
    launch = json.loads((source/'launch.json').read_text())
    if launch.get('complete') is not True:
        raise ValueError('Source archival is not terminal; refuse live mutable MPS files')
    record = json.loads((source/'result.json').read_text())
    identity = record.get('restoration', {})
    for key in ['source_npz_sha256', 'root_archive_sha256']:
        if not restoration.get(key) or identity.get(key) != restoration[key]:
            raise ValueError(f'Response reference mismatch: {key}')
    if (identity.get('ci_reoptimization_performed') is not False
            or identity.get('orbital_reoptimization_performed') is not False):
        raise ValueError('Source response did not retain the archived reference')
    if (record.get('quantity') != quantity or record.get('certificate', {}).get('state') != state
            or record.get('response_M') != obj._m_compress):
        raise ValueError('Response perturbation or compression cap mismatch')
    saved = record.get('response_vectors', {}).get(which)
    if not saved or saved.get('complete') is not True:
        raise ValueError('Source has no complete saved iterate of the requested kind')
    filename = saved['kappa_file']
    if Path(filename).name != filename or sha(source/filename) != saved['kappa_sha256']:
        raise ValueError('Response orbital-vector identity failed')
    prefix = 'INITIALRESP' if which == 'initial' else 'FINALRESP'
    tags = [f'{prefix}CI{i}' for i in range(obj.nstates)]
    if saved['ci_tags'] != tags:
        raise ValueError('Unexpected response CI tags or root count')
    with np.load(source/filename, allow_pickle=False) as data:
        kappa = data['kappa'].copy()
    if (kappa.shape != (obj.nmo, obj.nmo) or not np.isrealobj(kappa)
            or not np.isfinite(kappa).all()
            or not np.allclose(kappa, -kappa.T, atol=1e-12, rtol=0)):
        raise ValueError('Malformed orbital response vector')
    archive_path = source/'response_mps.tar.gz'
    archive_hash = sha(archive_path)
    if record.get('response_archive_sha256') not in {None, archive_hash}:
        raise ValueError('Response archive checksum mismatch')
    found = set()
    with tarfile.open(archive_path, 'r:gz') as archive:
        members = archive.getmembers()
        if any(not m.isfile() or Path(m.name).name != m.name for m in members):
            raise ValueError('Invalid response archive entry')
        for member in members:
            selected = [tag for tag in tags if tag in member.name]
            if not selected:
                continue
            found.update(selected)
            with archive.extractfile(member) as inp, (scratch/member.name).open('wb') as out:
                shutil.copyfileobj(inp, out)
    if found != set(tags):
        raise ValueError('Response archive is missing CI tensors')
    # Use fresh tags so subsequent exports cannot overwrite a loaded guess.
    ci = []
    with obj._use_su2_frame():
        for i, tag in enumerate(tags):
            ket = obj._driver_su2.load_mps(tag)
            sites = getattr(ket, 'n_sites', None)
            if sites is None:
                sites = getattr(ket.info, 'n_sites', None)
            if sites != obj.ncas or ket.info.target != obj._state_mps[i].info.target:
                raise ValueError('Response MPS sites or quantum sector mismatch')
            def boundaries(mps):
                return tuple(tuple((d.quanta[j], int(d.n_states[j])) for j in range(d.n))
                    for d in (mps.info.left_dims_fci[0], mps.info.right_dims_fci[-1]))
            if boundaries(ket) != boundaries(obj._state_mps[i]):
                raise ValueError('Response MPS spin embedding mismatch')
            ci.append(obj._copy_mps(ket, tag=obj._new_tag(f'RESTORED-RESPONSE-{i}')))
    from cp_dmrg_response_mps_krylov import MPSKrylovVector
    vector = MPSKrylovVector(obj, kappa, ci, label='RESTORED-RESPONSE-GUESS')
    stored_cert = record['certificate'] if which == 'final' else record['initial_certificate']
    # The first prototype mislabeled its first retained iterate as zero;
    # its per-attempt candidate certificate identifies the saved tensors.
    if which == 'initial' and record.get('engine_commit', '').startswith('7fd5734'):
        stored_cert = next(a['candidate_certificate'] for a in record['adaptive_history'] if a['retained'])
    info = {'source': str(source), 'which': which, 'source_job': record.get('job'),
        'source_complete': record.get('complete'),
        'source_run_was_qualified': record.get('pass') is True,
        'source_result_sha256': sha(source/'result.json'),
        'source_launch_sha256': sha(source/'launch.json'),
        'response_archive_sha256': archive_hash, 'kappa_sha256': saved['kappa_sha256'],
        'stored_certificate': stored_cert,
        'source_execution_wall_s': record.get('execution_wall_s'),
        'requires_parent_cost_accounting': True,
        'numerically_accepted': False,
        'meaning': 'Structurally checked trial only; new operator certification and independent strict cold reload required.'}
    return vector, info


def load_response_guess(obj, response_dir, scratch_dir, *, restoration,
                        quantity, state, which='final', diagnostic_path=None):
    vector, info = read_response_archive_for_recertification(obj, response_dir, scratch_dir,
        restoration=restoration, quantity=quantity, state=state, which=which)
    stored_cert = info['stored_certificate']
    from response_contract import require_same_contract
    require_same_contract(obj, stored_cert)
    from certified_response import certify_response
    fresh = certify_response(obj, vector, state=state,
        rhs_kind='nac' if quantity == 'nac' else 'grad',
        nac_pair=(0,1) if quantity == 'nac' else None,
        tol=stored_cert['residual_tol'], solver='restored_response_guess')
    old_rel, new_rel = stored_cert['true_residual_relative'], fresh.true_residual_relative
    evidence = {'source':str(response_dir),'which':which,
                'response_archive_sha256':info['response_archive_sha256'],
                'stored_certificate':stored_cert,'fresh_certificate':fresh.to_dict(),
                'absolute_residual_difference':float(abs(new_rel-old_rel)),
                'matching_rtol':1e-3,'matching_atol':1e-9,
                'diagnostic_only':True,'derivatives_released':False}
    if diagnostic_path is not None:
        from adaptive_response import _finite_diagnostic
        Path(diagnostic_path).write_text(json.dumps(_finite_diagnostic(evidence),indent=2,allow_nan=False)+'\n')
    if (not np.isfinite([old_rel,new_rel]).all()
            or not np.isclose(old_rel,new_rel,rtol=1e-3,atol=1e-9)):
        raise ResponseArchiveMismatch(evidence, vector)
    info.update(fresh_reapplication=fresh.to_dict(), numerically_accepted=True,
        meaning='Initial guess only. The new run must reapply its full response operator and higher-rank checks.')
    return vector, info
