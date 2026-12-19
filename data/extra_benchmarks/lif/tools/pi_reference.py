#!/usr/bin/env python
"""SA-DMRG-CASSCF polyene pi reference (engine build_robust), any basis.

P1/P2 SNAPSHOT of tools/pi_reference.py; only change: --fallback-orbital-tol takes a LIST of
fallback tolerances (tried in turn), needed for strongly truncated state bond dimensions.

Same protocol as the engine's benchmarks/reproducible_derivatives/run_pi_reference.py
--reference-only (idealized all-trans geometry polyene_geometry(n), pi CAS(n,n), Boys-
localized active orbitals ordered by centre, SA-n equal weights, state M, FCI-free
build, exported REFROOT MPSs) with two additions:
  * --basis (stored as result.json 'system', which the engine's restore_pi_reference
    reads).  STO-3G uses the engine's select_pi_active; larger bases use the
    mirror-plane parity of the AOs (pz, dxz, dyz are odd under z -> -z for a planar
    molecule in the xy plane): all occupied pi MOs + the lowest n/2 virtual pi MOs.
  * the REFROOT files are archived to <out>/reference_mps.tar.gz (the restore input);
    the native MPS directory lives in node-local scratch.
Writes <out>/{result.json, reference.npz, initial_reference.npz, reference_mps.tar.gz}.
A finished, passing output is left untouched (rerun = no-op).
"""
from __future__ import annotations

import argparse
import json
import os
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

ANG = 1.8897261246257702


def select_pi_parity(mol, mf, n_pi):
    """pi active space by mirror-plane parity (planar molecule in the xy plane)."""
    labels = mol.ao_labels()
    odd = []
    for i, lab in enumerate(labels):
        t = lab.split()
        if len(t) >= 3 and (t[2].endswith('pz') or t[2].endswith('dxz') or t[2].endswith('dyz')):
            odd.append(i)
    coords = mol.atom_coords()
    if np.max(np.abs(coords[:, 2])) > 1e-10:
        raise RuntimeError('molecule is not in the xy plane')
    mo = mf.mo_coeff
    S = mf.get_ovlp()
    pichar = np.einsum('ai,ai->i', mo[odd, :], (S @ mo)[odd, :])
    if np.max(np.minimum(np.abs(pichar), np.abs(1 - pichar))) > 1e-6:
        raise RuntimeError('MOs are not pure sigma/pi (symmetry broken)')
    occ = mf.mo_occ > 0
    pi = pichar > 0.5
    pi_occ = [i for i in range(mo.shape[1]) if pi[i] and occ[i]]
    pi_vir = [i for i in range(mo.shape[1]) if pi[i] and not occ[i]]
    if len(pi_occ) != n_pi // 2:
        raise RuntimeError(f'expected {n_pi // 2} occupied pi MOs, found {len(pi_occ)}')
    pi_vir = sorted(pi_vir, key=lambda i: mf.mo_energy[i])[:n_pi // 2]
    active = sorted(pi_occ + pi_vir, key=lambda i: mf.mo_energy[i])
    core = [i for i in range(mo.shape[1]) if occ[i] and not pi[i]]
    ncore = (mol.nelectron - n_pi) // 2
    if len(core) != ncore:
        raise RuntimeError('core count mismatch')
    rest = sorted([i for i in range(mo.shape[1]) if i not in core and i not in active], key=lambda i: mf.mo_energy[i])
    order = sorted(core, key=lambda i: mf.mo_energy[i]) + active + rest
    return n_pi, n_pi, mo[:, order], dict(pi_character_active=[float(pichar[i]) for i in active],
                                          active_mo_energies=[float(mf.mo_energy[i]) for i in active],
                                          n_pi_total=int(pi.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ncarbon', type=int, required=True)
    ap.add_argument('--basis', default='sto-3g')
    ap.add_argument('--layout', choices=['canonical', 'localized'], default='localized')
    ap.add_argument('--state-m', type=int, default=256)
    ap.add_argument('--nroots', type=int, default=3)
    ap.add_argument('--seed', type=int, default=20260909)
    ap.add_argument('--threads', type=int, default=None)
    ap.add_argument('--stack-mb', type=int, default=8000)
    ap.add_argument('--orbital-tol', type=float, default=1e-6)
    ap.add_argument('--fallback-orbital-tol', type=float, nargs='*', default=None,
                    help='if the build at --orbital-tol fails qualification, rebuild at these tolerances in turn')
    ap.add_argument('--sweep-tol', type=float, default=1e-10)
    ap.add_argument('--davidson-tol', type=float, default=None)
    ap.add_argument('--min-scratch-gib', type=float, default=5.0)
    ap.add_argument('--engine', type=Path, default=C.ENGINE)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rfile = out / 'result.json'
    if rfile.exists():
        old = json.loads(rfile.read_text())
        if old.get('complete') and old.get('pass') and (out / 'reference_mps.tar.gz').exists():
            print('reference already complete:', out)
            return 0
        os.replace(rfile, out / f"result.failed_{time.strftime('%Y%m%d_%H%M%S')}.json")
    threads = C.thread_count(args.threads)
    result = {'protocol': 'independent_pi_reference_v1',
              'arguments': dict(ncarbon=args.ncarbon, layout=args.layout, state_m=args.state_m, nroots=args.nroots,
                                seed=args.seed, threads=threads, stack_mb=args.stack_mb, orbital_tol=args.orbital_tol,
                                sweep_tol=args.sweep_tol, davidson_tol=args.davidson_tol, basis=args.basis,
                                out=str(out)),
              'system': {'basis': args.basis, 'charge': 0, 'spin': 0},
              'tool': 'jpca_v6 tools/pi_reference.py (engine build_robust; reference-only)',
              'complete': False, 'pass': False, 'records': []}
    meter = C.Meter()
    scratch = None

    def save():
        result['wall_s'] = meter.elapsed()
        result['max_rss_KiB'] = int(C.peak_rss_gib() * 1024 ** 2)
        C.write_json(rfile, result)
    try:
        C.import_engine(args.engine)
        sys.path.insert(0, str(Path(args.engine) / 'benchmarks/large_active_space'))
        result['engine'] = C.engine_identity(args.engine, verify_manifest=False)
        result['commit'] = result['engine'].get('commit')
        result['runtime'] = C.runtime_identity()
        scratch, result['scratch'] = C.make_scratch(args.min_scratch_gib, prefix='jpca-ref-')
        os.environ['PYSCF_TMPDIR'] = str(scratch)
        save()
        from pyscf import gto, scf, lo, lib
        import pyscf
        import scipy
        lib.num_threads(threads)
        from run_polyene_beyond_fci import polyene_geometry, select_pi_active
        from certified_engine import build_robust
        from fci_free_guard import DenseBridgeSentinel
        geom = polyene_geometry(args.ncarbon)
        atoms = [a for a, _ in geom]
        coords = np.array([r for _, r in geom]) * ANG
        mol = gto.M(atom=geom, basis=args.basis, spin=0, verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1e-12)
        if not mf.converged:
            raise RuntimeError('Initial RHF failed')
        result['nao'] = int(mol.nao)
        if args.basis.lower().replace('-', '') == 'sto3g':
            ncas, nelecas, mo = select_pi_active(mol, mf, args.ncarbon)
            result['active_selection'] = 'engine select_pi_active (C-pz Mulliken > 0.5)'
        else:
            ncas, nelecas, mo, sel = select_pi_parity(mol, mf, args.ncarbon)
            result['active_selection'] = dict(method='mirror-plane parity: all occupied pi + lowest n/2 virtual pi', **sel)
        nc = (mol.nelectron - nelecas) // 2
        before = mo[:, nc:nc + ncas].copy()
        if args.layout == 'localized':
            loc = lo.Boys(mol, before)
            loc.conv_tol = 1e-10
            active = loc.kernel()
            rao = mol.intor('int1e_r', comp=3)
            centers = np.einsum('pi,xpq,qi->ix', active, rao, active)
            order = np.lexsort((centers[:, 2], centers[:, 1], centers[:, 0]))
            mo[:, nc:nc + ncas] = active[:, order]
        ov = before.T @ mol.intor('int1e_ovlp') @ mo[:, nc:nc + ncas]
        result['initial_active_projector_sigma_min'] = float(np.linalg.svd(ov, compute_uv=False).min())
        if result['initial_active_projector_sigma_min'] < 1 - 1e-8:
            raise RuntimeError('Localization changed active subspace')
        np.savez(out / 'initial_reference.npz', mo=mo, coords_bohr=coords, atoms=np.array(atoms))
        result['software'] = {'pyscf': pyscf.__version__, 'numpy': np.__version__, 'scipy': scipy.__version__}
        C.log('Starting native SA-DMRG-CASSCF build', args.basis, f'CAS({nelecas},{ncas})', 'nao', mol.nao)
        save()
        tols = [args.orbital_tol] + list(args.fallback_orbital_tol or [])
        result['failed_builds'] = []
        t0 = time.monotonic()
        for k, tol in enumerate(tols):
            mpsdir = scratch / f'mps{k}'
            mol, mc, solver, build = build_robust(
                atoms, coords, basis=args.basis, ncas=ncas, nelecas=nelecas, nroots=args.nroots,
                weights=[1 / args.nroots] * args.nroots, mo_guess=mo, max_bond_dim=args.state_m, force_fci_free=True,
                threads=threads, stack_mem_mb=args.stack_mb, dmrg_seed=args.seed, mps_persistent_dir=mpsdir,
                dmrg_sweep_tol=args.sweep_tol, orbital_gradient_tol=tol, dmrg_davidson_tol=args.davidson_tol)
            result['arguments']['orbital_tol'] = tol
            if build['converged'] and build['build_health']['overall'] != 'FAIL':
                break
            if k + 1 < len(tols):
                C.log(f'build at orbital tol {tol} failed qualification; retrying at {tols[k + 1]}')
                result['failed_builds'].append(dict(orbital_tol=tol, converged=build.get('converged'),
                                                    orbital_gradient_norm=build.get('orbital_gradient_norm'),
                                                    health=build['build_health']['overall'], wall_s=build.get('wall_s')))
                save()
        result['build_call_wall_s'] = time.monotonic() - t0
        result['build'] = build
        if build['converged']:
            tags = []
            for i, ket in enumerate(mc.fcisolver._kets):
                tag = f'REFROOT{i}'
                copied = mc.fcisolver._driver.copy_mps(ket, tag)
                copied.save_data()
                tags.append(tag)
            result['reference_root_tags'] = tags
        np.savez(out / 'reference.npz', mo=mc.mo_coeff, e_states=mc.e_states, coords_bohr=coords,
                 atoms=np.array(atoms), ncore=mc.ncore, ncas=mc.ncas, nelecas=mc.nelecas)
        save()
        if not build['converged'] or build['build_health']['overall'] == 'FAIL':
            raise RuntimeError('Reference failed qualification')
        roots = sorted(p for p in mpsdir.iterdir() if p.is_file() and 'REFROOT' in p.name)
        tmp = out / 'reference_mps.tmp.tar.gz'
        with tarfile.open(tmp, 'w:gz') as tar:
            for p in roots:
                tar.add(p, arcname=p.name, recursive=False)
        os.replace(tmp, out / 'reference_mps.tar.gz')
        result['archived_root_files'] = len(roots)
        result['dense_bridge'] = DenseBridgeSentinel.report()
        result['reference_qualified'] = not DenseBridgeSentinel.used
        result['derivatives_qualified'] = False
        result['qualification_scope'] = 'Electronic reference only; no gradient, NAC, response or state-M accuracy claim.'
        result['pass'] = result['reference_qualified']
        result['sha256'] = {n: C.sha256(out / n) for n in ['reference.npz', 'reference_mps.tar.gz']}
    except Exception as exc:
        result.update(error=repr(exc), traceback=traceback.format_exc())
        C.log(traceback.format_exc())
    finally:
        result['complete'] = True
        save()
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
    C.log(json.dumps({k: result.get(k) for k in ['pass', 'error', 'wall_s', 'max_rss_KiB']}))
    return 0 if result['pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
