"""Shared helpers for the jpca_v6 production / assembly tools.

Policy (author decision, 2026-12-10): derivatives are accepted by accuracy
(FCI for small systems, FD within its resolution for large ones).  Nothing in
this module refuses to assemble because a residual is large; every residual is
measured and reported.  The engine at ENGINE is imported read-only and is never
modified; numerical kernels are the engine's own.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import platform
import resource
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True  # engine archive is read-only: never write __pycache__ there

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ENGINE = ROOT
ENGINE_MANIFEST = ROOT / 'src/engine.json'
EXPECTED_COMMIT = '2b974dd010294736d36eb6ae57ea3c4654c028a0'
GIB = 1024 ** 3


# --------------------------------------------------------------------------
# small utilities
# --------------------------------------------------------------------------

def sha256(path, block=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(block), b''):
            h.update(chunk)
    return h.hexdigest()


def _clean(obj):
    """Make an object strict-JSON serialisable (non-finite floats -> None)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        obj = float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    return repr(obj)


def write_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(_clean(data), indent=1, allow_nan=False) + '\n')
    tmp.replace(path)


def append_jsonl(path, row):
    with open(path, 'a') as f:
        f.write(json.dumps(_clean(row), allow_nan=False) + '\n')


def log(*args):
    print(time.strftime('[%Y-%m-%d %H:%M:%S]'), *args, flush=True)


# --------------------------------------------------------------------------
# resources: wall / CPU / memory / scratch meters
# --------------------------------------------------------------------------

def _cpu_s():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def current_rss_gib():
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return None


def peak_rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


class Meter:
    """Wall/CPU/RSS meter; effective_cores = d(CPU)/d(wall) of this process."""

    def __init__(self, scratch=None):
        self.t0 = time.monotonic()
        self.c0 = _cpu_s()
        self.scratch = scratch
        self._last = (self.t0, self.c0)

    def elapsed(self):
        return time.monotonic() - self.t0

    def snap(self, since_last=True):
        t, c = time.monotonic(), _cpu_s()
        lt, lc = self._last
        row = dict(wall_s=t - self.t0, cpu_s=c - self.c0,
                   effective_cores_total=(c - self.c0) / max(t - self.t0, 1e-9),
                   rss_gib=current_rss_gib(), peak_rss_gib=peak_rss_gib())
        if since_last:
            row.update(interval_wall_s=t - lt, interval_cpu_s=c - lc,
                       interval_effective_cores=(c - lc) / max(t - lt, 1e-9))
            self._last = (t, c)
        if self.scratch is not None:
            try:
                row['scratch_free_gib'] = shutil.disk_usage(self.scratch).free / GIB
                row['scratch_used_by_job_gib'] = dir_size(self.scratch) / GIB
            except OSError:
                pass
        return row


def dir_size(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_blocks * 512
            except FileNotFoundError:
                pass
    return total


@contextlib.contextmanager
def timed(store, key):
    t, c = time.monotonic(), _cpu_s()
    try:
        yield
    finally:
        dt, dc = time.monotonic() - t, _cpu_s() - c
        row = store.setdefault(key, dict(calls=0, wall_s=0.0, cpu_s=0.0))
        row['calls'] += 1
        row['wall_s'] += dt
        row['cpu_s'] += dc
        row['effective_cores'] = row['cpu_s'] / max(row['wall_s'], 1e-9)


def wrap_method(obj, name, store, key=None):
    """Count calls and wall/CPU time of obj.name (read-only instrumentation)."""
    original = getattr(obj, name)
    key = key or name

    def wrapper(*args, **kwargs):
        with timed(store, key):
            return original(*args, **kwargs)
    setattr(obj, name, wrapper)
    return original


# --------------------------------------------------------------------------
# threading
# --------------------------------------------------------------------------

def thread_count(requested=None):
    if requested:
        return int(requested)
    return int(os.environ.get('SLURM_CPUS_PER_TASK') or os.environ.get('OMP_NUM_THREADS') or 1)


def patch_block2_mkl_threads(n_mkl):
    """Make every pyblock2 DMRGDriver use nested MKL threading (opt-in).

    The engine constructs its drivers with n_threads only, which gives
    block2's default Threading(OperatorBatchedGEMM|Global, n, n, 1): OpenMP over
    operator terms, single-threaded MKL inside each GEMM.  With n_mkl > 1 the
    driver uses n/n_mkl operator threads x n_mkl MKL threads (block2's own
    supported nested mode).  Same arithmetic, different summation order.
    """
    n_mkl = int(n_mkl)
    if n_mkl <= 1:
        return False
    from pyblock2.driver import core
    original = core.DMRGDriver.__init__
    if getattr(original, '_jpca_patched', False):
        return True

    def init(self, *args, **kwargs):
        n = kwargs.get('n_threads')
        if 'n_mkl_threads' not in kwargs and n is not None and int(n) >= n_mkl and int(n) % n_mkl == 0:
            kwargs['n_mkl_threads'] = n_mkl
        return original(self, *args, **kwargs)
    init._jpca_patched = True
    core.DMRGDriver.__init__ = init
    return True


def set_openblas_threads(n):
    """Runtime override of the OpenBLAS pool used by numpy/scipy/pyscf."""
    import ctypes
    done = []
    for line in Path('/proc/self/maps').read_text().splitlines():
        path = line.split()[-1] if '/' in line else ''
        if 'openblas' in path and path not in done:
            try:
                lib = ctypes.CDLL(path, mode=os.RTLD_NOLOAD | os.RTLD_GLOBAL)
                lib.openblas_set_num_threads(int(n))
                done.append(path)
            except (OSError, AttributeError):
                pass
    return done


def threading_report():
    import block2
    th = block2.Global.threading
    out = {}
    for name in ['n_threads_global', 'n_threads_op', 'n_threads_quanta', 'n_threads_mkl']:
        try:
            out[name] = int(getattr(th, name))
        except Exception:
            pass
    for name in ['seq_type', 'type']:
        try:
            out[name] = str(getattr(th, name))
        except Exception:
            pass
    out['env'] = {k: os.environ.get(k) for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                                  'OMP_PROC_BIND', 'OMP_PLACES', 'OMP_WAIT_POLICY',
                                                  'OPENBLAS_THREAD_TIMEOUT', 'SLURM_CPUS_PER_TASK']}
    out['affinity_cpus'] = len(os.sched_getaffinity(0))
    return out


# --------------------------------------------------------------------------
# engine import / identity
# --------------------------------------------------------------------------

def import_engine(engine=ENGINE):
    engine = Path(engine)
    for p in [str(engine / 'sharc_interface'), str(engine / 'src/dmrg_analytic_dev')]:
        if p not in sys.path:
            sys.path.insert(0, p)
    return engine


def engine_identity(engine=ENGINE, verify_manifest=True):
    engine = Path(engine).resolve()
    info = dict(path=str(engine))
    if (engine / '.git').exists():
        try:
            info['checkout_commit'] = subprocess.check_output(
                ['git', '-C', str(engine), 'rev-parse', 'HEAD'], text=True,
                env=dict(os.environ, GIT_OPTIONAL_LOCKS='0'), timeout=60,
                stderr=subprocess.PIPE).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            info['commit_error'] = repr(exc)
    # The public release has a separate Git history. Identify kernels by their manifest.
    info['commit'] = json.loads(ENGINE_MANIFEST.read_text())['commit'] if Path(engine) == ENGINE else info.get('checkout_commit')
    info['expected_commit'] = EXPECTED_COMMIT
    info['commit_matches_expected'] = info.get('commit') == EXPECTED_COMMIT
    if verify_manifest and ENGINE_MANIFEST.exists():
        try:
            man = json.loads(ENGINE_MANIFEST.read_text())
            bad = [p for p, d in man.get('files', {}).items() if sha256(engine / p) != d]
            info['manifest'] = str(ENGINE_MANIFEST)
            info['manifest_commit'] = man.get('commit')
            info['manifest_files_checked'] = len(man.get('files', {}))
            info['manifest_mismatches'] = bad
        except Exception as exc:
            info['manifest_error'] = repr(exc)
    return info


def runtime_identity():
    import pyscf
    import scipy
    return dict(host=platform.node(), python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, pyscf=pyscf.__version__,
                slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                slurm_array_task=os.environ.get('SLURM_ARRAY_TASK_ID'),
                slurm_restart_count=os.environ.get('SLURM_RESTART_COUNT'),
                slurm_cpus=os.environ.get('SLURM_CPUS_PER_TASK'),
                slurm_mem_per_node_mb=os.environ.get('SLURM_MEM_PER_NODE'),
                slurm_partition=os.environ.get('SLURM_JOB_PARTITION'))


# --------------------------------------------------------------------------
# scratch
# --------------------------------------------------------------------------

def make_scratch(min_free_gib, prefix='jpca-v6-'):
    """Private node-local scratch with a free-space check (fail fast, cheap)."""
    base = Path(tempfile.gettempdir())
    free = shutil.disk_usage(base).free / GIB
    if free < min_free_gib:
        raise RuntimeError(f'Node-local scratch {base} has {free:.1f} GiB free < required {min_free_gib} GiB')
    top = Path(tempfile.mkdtemp(prefix=prefix, dir=base))
    return top, dict(base=str(base), free_gib_at_start=free, required_gib=min_free_gib, private_dir=str(top))


# --------------------------------------------------------------------------
# reference restore and response construction (engine calls)
# --------------------------------------------------------------------------

def restore_reference(ref_dir, native, threads, stack_mb):
    """Restore a stored SA-DMRG-CASSCF reference. The engine's restore runs an RHF only to create the PySCF mean-field
    object; the CASSCF then uses the STORED orbitals (mc.mo_coeff = mo) and is re-certified (orbital orthonormality,
    MPS/energy identity, orbital stationarity). At distorted (near-MECI, non-planar) geometries that RHF may not converge,
    which the engine treated as fatal (12-11 C4 MECI smoke). Here a non-converged RHF is only logged; all other checks
    stay in force."""
    from native_reference import restore_pi_reference
    import pyscf.scf as _scf
    _orig, flag = _scf.RHF, {}
    def _rhf(mol, *args, **kw):
        mf = _orig(mol, *args, **kw)
        _run = mf.run
        def run(*ra, **rk):
            r = _run(*ra, **rk)
            if not r.converged:
                flag['rhf_unconverged_ignored'] = True
                print('[restore_reference] RHF did not converge at this geometry; not used (stored CASSCF orbitals are)', flush=True)
                r.converged = True
            return r
        mf.run = run
        return mf
    _scf.RHF = _rhf
    try:
        mol, mc, sol, identity = restore_pi_reference(Path(ref_dir), Path(native), threads=threads,
                                                      stack_mem_mb=stack_mb)
    finally:
        _scf.RHF = _orig
    if isinstance(identity, dict) and flag:
        identity = dict(identity, **flag)
    return mol, mc, sol, identity


def configure_solver(sol, response_m, direct_sum_max_bytes=2 ** 32):
    """Response operator contract used by every C4-C20 production lineage."""
    sol.response_m_compress = int(response_m)
    sol.mps_fit_rank_policy = 'response'
    sol.reference_residual_mode = 'shifted'
    sol.mps_fit_tol = 1e-10
    sol.mps_fit_sweeps = 10
    sol.mps_fit_cutoff = 0.
    sol.reference_residual_fit = 'svd_refine'
    sol.reference_residual_svd_sweeps = 20
    sol.reference_residual_svd_tol = 1e-18
    sol.certificate_norm_mode = 'direct_sum'
    sol.certificate_norm_max_bytes = int(direct_sum_max_bytes)


def make_response(mc, sol, response_m, *, addition='svd_round', direct_sum_max_bytes=2 ** 32,
                  svd_diag_dir=None):
    from analytic_cp_sharc import _make_mps_krylov_response
    configure_solver(sol, response_m, direct_sum_max_bytes)
    obj = _make_mps_krylov_response(mc)
    obj._cleanup_private_overlap_copies = True  # releases private overlap copies (scratch)
    if addition not in ('native', 'svd_round'):
        raise ValueError('addition must be native or svd_round')
    obj._mps_addition_method = addition
    obj._mps_svd_max_storage_bytes = int(direct_sum_max_bytes)
    if svd_diag_dir is not None:
        Path(svd_diag_dir).mkdir(parents=True, exist_ok=True)
        obj._svd_diagnostic_dir = str(svd_diag_dir)
    return obj


def rhs_kind(quantity):
    return 'nac' if quantity == 'nac' else 'grad'


def cert_state(quantity, state, pair):
    return int(pair[0]) if quantity == 'nac' else int(state)


def build_rhs(obj, quantity, state, pair):
    rhs = obj.build_rhs_nac_mps(tuple(pair)) if quantity == 'nac' else obj.build_rhs_mps(int(state))
    rhs, _ = obj.project_vector_ci_mps(rhs, label='JPCA-RHS', mode='all')
    return rhs


def private_copy(obj, vec, label='ASM'):
    from cp_dmrg_response_mps_krylov import MPSKrylovVector
    return MPSKrylovVector(obj, np.array(vec.kappa, copy=True),
                           [obj._copy_mps(x, tag=obj._new_tag(f'{label}{i}')) for i, x in enumerate(vec.ci_mps)],
                           label=label)


def assemble(mc, obj, vec, quantity, state, pair):
    """Lagrange assembly from a response vector (engine kernel); never gated.

    Uses a private copy so native contractions cannot move the canonical
    centre of a vector the solver is still using.
    """
    from analytic_cp_sharc import assemble_grad_nac_from_mps_responses
    z = private_copy(obj, vec)
    if quantity == 'nac':
        key = ('nac', tuple(int(x) for x in pair))
        out = assemble_grad_nac_from_mps_responses(mc, obj, {key: z}, gradient_states=[], nac_pairs=[key[1]])
        value = out['nac'][key[1]]
    else:
        key = ('grad', int(state))
        out = assemble_grad_nac_from_mps_responses(mc, obj, {key: z}, gradient_states=[int(state)], nac_pairs=[])
        value = out['grad'][int(state)]
    value = np.asarray(value, dtype=float)
    return value


def vector_is_zero(obj, vec):
    if np.any(np.asarray(vec.kappa) != 0):
        return False
    for m in vec.ci_mps:
        if abs(float(obj._mps_overlap(m, m))) != 0.0:
            return False
    return True


def measure_residual(obj, vec, rhs, quantity, state, pair, tol=1e-5, residual_direction='exact_normalized'):
    """One fresh full-operator application: true relative residual + leakage."""
    from certified_response import certify_response
    cert = certify_response(obj, vec, state=cert_state(quantity, state, pair), tol=float(tol),
                            solver='jpca_v6_reapplication', rhs=rhs, project=False,
                            rhs_kind=rhs_kind(quantity),
                            nac_pair=tuple(pair) if quantity == 'nac' else None,
                            residual_direction=residual_direction, exact_import_validation=True)
    d = cert.to_dict()
    return d


# --------------------------------------------------------------------------
# saved response vectors (load / save)
# --------------------------------------------------------------------------

def _source_metadata(src):
    """Stored (historical) certificate of a saved iterate, whatever the layout."""
    src = Path(src)
    meta = dict(layout=None)
    for name in ['result.json', 'progress.json', 'meta.json']:
        p = src / name
        if not p.exists():
            continue
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        cert = d.get('certificate') or d.get('current_certificate') or d.get('stored_certificate')
        if isinstance(cert, dict):
            meta.update(layout=name, stored_relative_residual=cert.get('true_residual_relative'),
                        stored_response_bond_dim=cert.get('response_bond_dim'),
                        stored_state=cert.get('state'),
                        stored_operator_contract=cert.get('extra', {}).get('operator_contract'))
        for k in ['quantity', 'response_M', 'engine_commit', 'job', 'rhs_kind', 'state', 'nac_pair', 'iterations']:
            if k in d and k not in meta:
                meta['stored_' + k] = d[k]
        if 'restoration' in d:
            meta['stored_reference_npz_sha256'] = d['restoration'].get('source_npz_sha256')
        if meta['layout']:
            break
    return meta


def load_saved_response(obj, src, native, label='LOADED'):
    """Load finalresp.npz + response_mps.tar.gz (any checkpoint layout).

    Structural checks only (shapes, sites, quantum sectors); no numerical
    acceptance.  Returns (MPSKrylovVector owned by obj, metadata).
    """
    from cp_dmrg_response_mps_krylov import MPSKrylovVector
    src, native = Path(src), Path(native)
    kfile = src / 'finalresp.npz'
    afile = src / 'response_mps.tar.gz'
    if not kfile.exists() or not afile.exists():
        raise FileNotFoundError(f'{src}: needs finalresp.npz and response_mps.tar.gz')
    with np.load(kfile, allow_pickle=False) as z:
        kappa = np.array(z['kappa'], dtype=float, copy=True)
    if kappa.shape != (obj.nmo, obj.nmo) or not np.isfinite(kappa).all():
        raise ValueError(f'orbital response shape {kappa.shape} != {(obj.nmo, obj.nmo)}')
    antisym = float(np.max(np.abs(kappa + kappa.T))) if kappa.size else 0.0
    tags = [f'FINALRESPCI{i}' for i in range(obj.nstates)]
    # remove stale exports/loads with the same tags (previous source in this process)
    for p in native.iterdir():
        if p.is_file() and 'FINALRESPCI' in p.name:
            p.unlink()
    found = set()
    with tarfile.open(afile, 'r:gz') as archive:
        for member in archive.getmembers():
            if not member.isfile() or Path(member.name).name != member.name:
                raise ValueError(f'invalid archive member {member.name!r}')
            sel = [t for t in tags if t in member.name]
            if not sel:
                continue
            found.update(sel)
            with archive.extractfile(member) as inp, (native / member.name).open('wb') as out:
                shutil.copyfileobj(inp, out)
    if found != set(tags):
        raise ValueError(f'archive missing CI tensors: {sorted(set(tags) - found)}')
    ci, bonds = [], []
    refs = getattr(obj, '_state_mps', None) or getattr(obj, '_mps_states')
    with obj._use_su2_frame():
        for i, tag in enumerate(tags):
            ket = obj._driver_su2.load_mps(tag)
            sites = getattr(ket, 'n_sites', None) or getattr(ket.info, 'n_sites', None)
            if sites != obj.ncas or ket.info.target != refs[i].info.target:
                raise ValueError('response MPS sites / quantum sector mismatch')

            def boundaries(mps):
                return tuple(tuple((d.quanta[j], int(d.n_states[j])) for j in range(d.n))
                             for d in (mps.info.left_dims_fci[0], mps.info.right_dims_fci[-1]))
            if boundaries(ket) != boundaries(refs[i]):
                raise ValueError('response MPS spin embedding mismatch')
            bonds.append(int(ket.info.bond_dim))
            ci.append(obj._copy_mps(ket, tag=obj._new_tag(f'{label}-{i}')))
    for p in native.iterdir():
        if p.is_file() and 'FINALRESPCI' in p.name:
            p.unlink()
    vec = MPSKrylovVector(obj, kappa, ci, label=label)
    meta = dict(source=str(src), kappa_file=str(kfile), kappa_sha256=sha256(kfile),
                archive=str(afile), archive_sha256=sha256(afile), archive_bytes=afile.stat().st_size,
                kappa_antisymmetry_error=antisym, ci_bond_dims=bonds, **_source_metadata(src))
    return vec, meta


def save_response(obj, vec, dest, native, extra=None):
    """Archive a response vector (kappa npz + CI MPS tarball) to dest."""
    from response_artifacts import save_response_vector
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    native = Path(native)
    saved = save_response_vector(obj, vec, dest, prefix='FINALRESP')
    members = sorted(p for p in native.iterdir() if p.is_file() and any(t in p.name for t in saved['ci_tags']))
    if not members:
        raise RuntimeError('no exported CI tensors found in native scratch')
    tmp = dest / 'response_mps.tmp.tar.gz'
    with tarfile.open(tmp, 'w:gz', compresslevel=1) as tar:
        for m in members:
            tar.add(m, arcname=m.name, recursive=False)
    os.replace(tmp, dest / 'response_mps.tar.gz')
    for m in members:  # exported copies are only needed for the archive
        try:
            m.unlink()
        except FileNotFoundError:
            pass
    info = dict(path=str(dest), kappa_sha256=saved['kappa_sha256'],
                archive_sha256=sha256(dest / 'response_mps.tar.gz'),
                archive_bytes=(dest / 'response_mps.tar.gz').stat().st_size, ci_tags=saved['ci_tags'])
    write_json(dest / 'meta.json', dict(info, **(extra or {})))
    return info


def _collect_mps_tags(roots, max_depth=3):
    """Tags of every block2 MPS reachable from roots (objects, lists, dicts)."""
    tags, seen = set(), set()

    def visit(x, depth):
        if x is None or depth > max_depth or id(x) in seen:
            return
        seen.add(id(x))
        if isinstance(x, (str, bytes, int, float, bool, np.ndarray)):
            return
        info = getattr(x, 'info', None)
        tag = getattr(info, 'tag', None) if info is not None and not isinstance(x, dict) else None
        if isinstance(tag, str) and tag:
            tags.add(tag)
            return
        if isinstance(x, dict):
            for v in x.values():
                visit(v, depth + 1)
        elif isinstance(x, (list, tuple, set)):
            for v in x:
                visit(v, depth + 1)
        elif hasattr(x, 'ci_mps'):
            visit(x.ci_mps, depth + 1)
    for r in roots:
        visit(r, 0)
    return tags


def clean_transient_files(obj, native, keep_files, vectors):
    """Delete native files created after keep_files unless they belong to an MPS
    still reachable from the response object (its caches) or from `vectors`.

    Only used between independent residual re-applications in assemble_saved;
    each new fit rebuilds its environments, so transient environment / sigma
    files of a finished application are not needed again.
    """
    roots = list(vectors) + [v for k, v in vars(obj).items() if k not in ('mc', 'mol', 'mf')]
    keep_tags = _collect_mps_tags(roots)
    removed, freed = 0, 0
    for p in Path(native).iterdir():
        if not p.is_file() or p.name in keep_files or any(t in p.name for t in keep_tags):
            continue
        try:
            freed += p.stat().st_blocks * 512
            p.unlink()
            removed += 1
        except FileNotFoundError:
            pass
    return dict(removed_files=removed, freed_gib=freed / GIB, kept_tags=len(keep_tags))


# --------------------------------------------------------------------------
# comparisons
# --------------------------------------------------------------------------

def compare_to_target(value, target, quantity):
    value, target = np.asarray(value, float), np.asarray(target, float)
    if value.shape != target.shape:
        return dict(error='shape mismatch', value_shape=value.shape, target_shape=target.shape)
    if quantity == 'nac':
        ep, em = np.linalg.norm(value - target), np.linalg.norm(value + target)
        phase = 1 if ep <= em else -1
        diff = value - phase * target
        return dict(kind='NAC (global phase aligned)', phase=phase, L2_error=float(np.linalg.norm(diff)),
                    max_abs_error=float(np.max(np.abs(diff))), target_L2=float(np.linalg.norm(target)),
                    relative_L2_error=float(np.linalg.norm(diff) / max(np.linalg.norm(target), 1e-300)))
    diff = value - target
    return dict(kind='gradient', max_abs_error=float(np.max(np.abs(diff))), L2_error=float(np.linalg.norm(diff)),
                target_max_abs=float(np.max(np.abs(target))))


def load_target(path, key):
    with np.load(path, allow_pickle=False) as z:
        t = np.array(z[key], copy=True)
        c = np.array(z['coords_bohr'], copy=True) if 'coords_bohr' in z.files else None
    return t, c


def save_derivative(path, value, mol, quantity, state, pair, extra=None):
    path = Path(path)
    np.savez(path, value=np.asarray(value), coords_bohr=mol.atom_coords(),
             atoms=np.array([mol.atom_symbol(i) for i in range(mol.natm)]),
             quantity=np.array(quantity), state=np.array(-1 if state is None else int(state)),
             pair=np.array(list(pair) if pair else [-1, -1]))
    return dict(path=str(path), sha256=sha256(path), norm=float(np.linalg.norm(value)),
                max_abs=float(np.max(np.abs(value))),
                translation_sum=np.asarray(value).sum(axis=0).tolist(), **(extra or {}))


# --------------------------------------------------------------------------
# signals
# --------------------------------------------------------------------------

class StopFlag:
    def __init__(self):
        self.signal = None
        for sig in (signal.SIGUSR1, signal.SIGTERM):
            signal.signal(sig, self._handler)

    def _handler(self, signum, frame):
        self.signal = int(signum)
        log(f'received signal {signum}; will stop at the next iteration boundary')

    def __bool__(self):
        return self.signal is not None
