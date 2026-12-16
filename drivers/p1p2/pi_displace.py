#!/usr/bin/env python
"""One energy-only displaced SA-DMRG-CASSCF point for a finite-difference check.

Same protocol as the engine's benchmarks/reproducible_derivatives/run_pi_displacement.py
(the analytic derivative is never read; the point restores the reference REFROOT MPSs
as its seed, projects the reference orbitals to the displaced geometry, re-optimises
orbitals + MPS at the same state M, and records energies, active-space continuity and
the state matching against the reference roots), with the basis taken from the
reference's result.json 'system' (the engine driver hard-codes STO-3G).  Native MPS
files live in node-local scratch.  Direction: engine named_directions (bla = unit
bond-length-alternation vector over the carbon backbone, central_cc, single_cc).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--reference', type=Path, required=True)
    ap.add_argument('--h', type=float, required=True, help='step (Bohr) along the unit direction')
    ap.add_argument('--sign', type=int, choices=[-1, 1], required=True)
    ap.add_argument('--direction', choices=['bla', 'central_cc', 'single_cc'], default='bla')
    ap.add_argument('--orbital-tol', type=float, nargs='*', default=None,
                    help='orbital-gradient tolerance(s): the first, then fallbacks if a build fails qualification '
                         '(default: the reference build tolerance)')
    ap.add_argument('--sweep-tol', type=float, default=1e-11)
    ap.add_argument('--davidson-tol', type=float, default=None)
    ap.add_argument('--threads', type=int, default=None)
    ap.add_argument('--stack-mb', type=int, default=8000)
    ap.add_argument('--min-scratch-gib', type=float, default=5.0)
    ap.add_argument('--engine', type=Path, default=C.ENGINE)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rfile = out / 'result.json'
    if rfile.exists():
        old = json.loads(rfile.read_text())
        if old.get('complete') and old.get('pass'):
            print('point already complete:', out)
            return 0
    ref = args.reference.resolve()
    threads = C.thread_count(args.threads)
    result = dict(protocol='independent_pi_displacement_v1', tool='jpca_v6 tools/pi_displace.py', reference=str(ref),
                  reference_sha256=C.sha256(ref / 'reference.npz'), seed_archive_sha256=C.sha256(ref / 'reference_mps.tar.gz'),
                  h_Bohr=args.h, sign=args.sign, direction=args.direction, threads=threads, complete=False, pass_=None)
    meter = C.Meter()
    scratch = None

    def save():
        result['wall_s'] = meter.elapsed()
        result['peak_rss_gib'] = C.peak_rss_gib()
        C.write_json(rfile, result)
    try:
        C.import_engine(args.engine)
        sys.path.insert(0, str(Path(args.engine) / 'benchmarks/large_active_space'))
        result['engine'] = C.engine_identity(args.engine, verify_manifest=False)
        result['runtime'] = C.runtime_identity()
        scratch, result['scratch'] = C.make_scratch(args.min_scratch_gib, prefix='jpca-fd-')
        import os
        os.environ['PYSCF_TMPDIR'] = str(scratch)
        source = json.loads((ref / 'result.json').read_text())
        if not source.get('complete') or not source.get('build', {}).get('converged') or not source.get('reference_root_tags'):
            raise RuntimeError('reference incomplete or without exported roots')
        model = source.get('system', {'basis': 'sto-3g', 'charge': 0, 'spin': 0})
        config = source['arguments']
        from pyscf import gto, lib
        lib.num_threads(threads)
        import fd_validation as fdv
        from certified_engine import build_robust
        from run_cas_directional_fd import named_directions
        from fci_free_guard import DenseBridgeSentinel
        from cross_geometry_overlap import cross_geometry_raw_overlap_matrix
        from scipy.optimize import linear_sum_assignment
        from types import SimpleNamespace
        with np.load(ref / 'reference.npz', allow_pickle=False) as z:
            atoms = z['atoms'].tolist()
            coords = np.array(z['coords_bohr'])
            mo = np.array(z['mo'])
            ncas = int(z['ncas'])
            nelec = tuple(map(int, z['nelecas']))
            nc = int(z['ncore'])
        q = named_directions(atoms, coords)[args.direction]
        if abs(np.linalg.norm(q) - 1) > 1e-12:
            raise RuntimeError('Direction normalization failed')
        shifted = coords + args.sign * args.h * q
        kw = dict(unit='Bohr', basis=model['basis'], charge=model.get('charge', 0), spin=model.get('spin', 0), verbose=0)
        mol0 = gto.M(atom=list(zip(atoms, coords)), **kw)
        molp = gto.M(atom=list(zip(atoms, shifted)), **kw)
        guess, projection = fdv.project_mo_to_new_geometry(mol0, molp, mo)
        mpsdir = scratch / 'mps'
        mpsdir.mkdir()
        with tarfile.open(ref / 'reference_mps.tar.gz', 'r:gz') as archive:
            for member in archive.getmembers():
                if not member.isfile() or Path(member.name).name != member.name:
                    raise ValueError('Invalid reference archive member')
                with archive.extractfile(member) as inp, (mpsdir / member.name).open('wb') as outp:
                    shutil.copyfileobj(inp, outp)
        nr = int(config['nroots'])
        base_tol = float(config.get('orbital_tol', source['build']['orbital_gradient_tolerance']))
        tols = [float(x) for x in args.orbital_tol] if args.orbital_tol else [base_tol]
        result.update(orbital_tol_ladder=tols, sweep_tol=args.sweep_tol, davidson_tol=args.davidson_tol,
                      basis=model['basis'], state_m=int(config['state_m']), failed_builds=[])
        save()
        t0 = time.monotonic()
        for k, orb_tol in enumerate(tols):
            if k:  # fresh seed copy for a retry
                shutil.rmtree(mpsdir, ignore_errors=True)
                mpsdir.mkdir()
                with tarfile.open(ref / 'reference_mps.tar.gz', 'r:gz') as archive:
                    for member in archive.getmembers():
                        with archive.extractfile(member) as inp, (mpsdir / member.name).open('wb') as outp:
                            shutil.copyfileobj(inp, outp)
            mol, mc, solver, build = build_robust(
                atoms, shifted, basis=model['basis'], ncas=ncas, nelecas=nelec, nroots=nr, weights=[1 / nr] * nr,
                mo_guess=guess, max_bond_dim=int(config['state_m']), force_fci_free=True, threads=threads,
                stack_mem_mb=args.stack_mb, dmrg_seed=int(config['seed']), mps_persistent_dir=mpsdir,
                dmrg_sweep_tol=args.sweep_tol, dmrg_davidson_tol=args.davidson_tol, orbital_gradient_tol=orb_tol)
            result['orbital_tol'] = orb_tol
            if build['converged'] and build['build_health']['overall'] != 'FAIL':
                break
            result['failed_builds'].append(dict(orbital_tol=orb_tol, converged=build.get('converged'),
                                                orbital_gradient_norm=build.get('orbital_gradient_norm'),
                                                wall_s=build.get('wall_s')))
            save()
        result['build_call_wall_s'] = time.monotonic() - t0
        cross = gto.intor_cross('int1e_ovlp', mol0, mol)
        sig = float(np.linalg.svd(mo[:, nc:nc + ncas].T @ cross @ mc.mo_coeff[:, nc:nc + ncas], compute_uv=False).min())
        raw_energy = np.asarray(build['e_states'])
        driver = mc.fcisolver._driver
        refs = [driver.load_mps(tag) for tag in source['reference_root_tags']]
        identity = driver.get_identity_mpo()
        refobj = SimpleNamespace(_driver_su2=driver, _su2_frame=driver.frame, _state_mps=refs,
                                 _mps_overlap=lambda a, b: float(driver.expectation(a, identity, b)))
        dispobj = SimpleNamespace(_driver_su2=driver, _su2_frame=driver.frame, _state_mps=list(mc.fcisolver._kets))
        overlaps, _, transport = cross_geometry_raw_overlap_matrix(refobj, dispobj, mol0, mol, mo, mc.mo_coeff, nc, ncas,
                                                                   nr, host_frame=driver.frame, tag='FD-STATE-CHECK-')
        ii, jj = linear_sum_assignment(-np.abs(overlaps))
        perm = np.empty(nr, dtype=int)
        perm[ii] = jj
        matched = np.abs(overlaps[ii, jj])
        state_sigma = float(np.linalg.svd(overlaps, compute_uv=False).min())
        energy = raw_energy[perm]
        checks = {'stationary': bool(build['converged']), 'build_health': build['build_health']['overall'] != 'FAIL',
                  'finite_energies': bool(np.isfinite(energy).all()), 'active_subspace': sig >= .98,
                  'state_subspace': state_sigma >= .95, 'matched_states': bool(np.min(matched) >= .90),
                  'matched_shift_policy': build['level_shift_used'] == source['build']['level_shift_used'],
                  'ground_root_order': bool(np.all(energy[0] <= energy[1:] + 1e-8)),
                  'no_dense_bridge': not DenseBridgeSentinel.used}
        result.update(build=build, e_states=energy.tolist(), raw_e_states=raw_energy.tolist(), active_sigma_min=sig,
                      checks=checks, raw_state_overlaps=overlaps.tolist(), state_permutation=perm.tolist(),
                      minimum_matched_state_overlap=float(np.min(matched)), state_subspace_sigma_min=state_sigma,
                      orbital_projection_sigma_min=float(projection) if np.ndim(projection) == 0 else None)
        result['pass'] = all(checks.values())
        np.savez(out / 'point.npz', mo=mc.mo_coeff, coords_bohr=shifted, q=q, e_states=energy)
    except Exception as exc:
        result.update(error=repr(exc), traceback=traceback.format_exc())
        C.log(traceback.format_exc())
    finally:
        result.pop('pass_', None)
        result['complete'] = True
        save()
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
    C.log(json.dumps({k: result.get(k) for k in ['pass', 'error', 'wall_s', 'e_states']}))
    return 0 if result.get('pass') else 1


if __name__ == '__main__':
    raise SystemExit(main())
