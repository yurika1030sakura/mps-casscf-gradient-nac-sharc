#!/usr/bin/env python
"""SA-DMRG-CASSCF reference at one geometry, warm-started from the previous
point, saved in the restore format read by prod_driver.py
(protocol independent_pi_reference_v1: reference.npz + reference_mps.tar.gz +
result.json), plus point.json with energies and state-continuity data.

Warm start: previous orbitals projected onto the new geometry
(fd_validation.project_mo_to_new_geometry) and the previous converged
multi-root MPS (XSTEP-ROOTMULTIROOT, same root count) as the DMRG guess.

State continuity: raw overlaps O[i,j] = <prev_i | new_j> with the engine's
cross-geometry orbital transport (cross_geometry_raw_overlap_matrix).  Roots
stay in adiabatic (energy) order; a root whose overlap with its predecessor is
negative is exported with its sign flipped (mps_linear_algebra.scale_mps_exact,
center tensor x -1), so NAC signs and the CI blocks of warm-start response
vectors are continuous along the path.  Energies/RDMs are sign-invariant.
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
import common as C  # noqa: E402
import numpy as np  # noqa: E402

XSTEP = 'XSTEP-ROOTMULTIROOT'


def tag_files(directory, tag):
    d = Path(directory)
    return sorted(p for p in d.iterdir() if p.is_file() and (p.name == f'{tag}-mps_info.bin' or f'.{tag}.' in p.name))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--geom', type=Path, required=True, help='npz with atoms, coords_bohr')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--prev', type=Path, default=None, help='previous reference dir (warm start + continuity)')
    p.add_argument('--guess', type=Path, default=None,
                   help='reference dir whose orbitals seed the FIRST point (projected if geometry differs)')
    p.add_argument('--nroots', type=int, default=2)
    p.add_argument('--state-m', type=int, default=256)
    p.add_argument('--seed', type=int, default=20260909)
    p.add_argument('--orbital-tol', type=float, default=1e-6)
    p.add_argument('--sweep-tol', type=float, default=1e-10)
    p.add_argument('--threads', type=int, default=None)
    p.add_argument('--stack-mb', type=int, default=12000)
    p.add_argument('--min-scratch-gib', type=float, default=5.0)
    p.add_argument('--tag', required=True, help='unique root-tag prefix for this point, e.g. P0007')
    p.add_argument('--test-flip-root', type=int, default=None, help='testing only: export this root with its sign flipped')
    a = p.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    threads = C.thread_count(a.threads)
    meter = C.Meter()
    R = dict(tool='refpoint.py', argv=sys.argv, complete=False, nroots=a.nroots, state_m=a.state_m,
             prev=str(a.prev) if a.prev else None, guess=str(a.guess) if a.guess else None, threads=threads)
    scratch = None
    try:
        C.import_engine()
        R['engine'] = C.engine_identity(verify_manifest=False)
        R['runtime'] = C.runtime_identity()
        scratch, R['scratch'] = C.make_scratch(a.min_scratch_gib, prefix='jpca-ref-')
        os.environ['PYSCF_TMPDIR'] = str(scratch)
        mpsdir = scratch / 'mps'
        mpsdir.mkdir()
        from pyscf import gto, lib
        lib.num_threads(threads)
        import fd_validation as fdv
        from certified_engine import build_robust
        from fci_free_guard import DenseBridgeSentinel
        with np.load(a.geom, allow_pickle=False) as z:
            atoms = [str(x) for x in z['atoms'].tolist()]
            coords = np.array(z['coords_bohr'], dtype=float)
        mol = gto.M(atom=list(zip(atoms, coords)), unit='Bohr', basis='sto-3g', spin=0, verbose=0)
        src = a.prev or a.guess
        if src is None:
            raise SystemExit('need --prev or --guess')
        with np.load(src / 'reference.npz', allow_pickle=False) as z:
            atoms0 = [str(x) for x in z['atoms'].tolist()]
            coords0 = np.array(z['coords_bohr'], dtype=float)
            mo0 = np.array(z['mo'])
            ncas, nelec, ncore = int(z['ncas']), tuple(map(int, z['nelecas'])), int(z['ncore'])
        if atoms0 != atoms:
            raise ValueError('atom list differs from the seed reference')
        src_meta = json.loads((src / 'result.json').read_text())
        mol0 = gto.M(atom=list(zip(atoms0, coords0)), unit='Bohr', basis='sto-3g', spin=0, verbose=0)
        guess, proj_sigma = fdv.project_mo_to_new_geometry(mol0, mol, mo0)
        R['mo_projection_sigma_min'] = proj_sigma
        R['displacement_from_seed_bohr'] = dict(max=float(np.max(np.abs(coords - coords0))),
                                                norm=float(np.linalg.norm(coords - coords0)))
        # previous roots + (same root count) multi-root DMRG guess
        prev_tags = []
        if a.prev is not None:
            prev_tags = list(src_meta['reference_root_tags'])
            same_nroots = int(src_meta.get('arguments', {}).get('nroots', len(prev_tags))) == a.nroots
            with tarfile.open(a.prev / 'reference_mps.tar.gz', 'r:gz') as tar:
                for m in tar.getmembers():
                    if not m.isfile() or Path(m.name).name != m.name:
                        raise ValueError(f'invalid archive member {m.name!r}')
                    if XSTEP in m.name and not same_nroots:
                        continue
                    with tar.extractfile(m) as inp, (mpsdir / m.name).open('wb') as fo:
                        shutil.copyfileobj(inp, fo)
            R['dmrg_warm_start'] = bool(same_nroots and tag_files(mpsdir, XSTEP))
        else:
            R['dmrg_warm_start'] = False
        t0 = time.monotonic()
        mol, mc, sol, build = build_robust(
            atoms, coords, basis='sto-3g', ncas=ncas, nelecas=nelec, nroots=a.nroots,
            weights=[1.0 / a.nroots] * a.nroots, mo_guess=guess, max_bond_dim=a.state_m,
            force_fci_free=True, threads=threads, stack_mem_mb=a.stack_mb, dmrg_seed=a.seed,
            mps_persistent_dir=mpsdir, dmrg_sweep_tol=a.sweep_tol, orbital_gradient_tol=a.orbital_tol)
        R['build_wall_s'] = time.monotonic() - t0
        R['build'] = build
        # The RHF 'scf_converged' check is irrelevant here: the CASSCF starts from the orbitals projected from the
        # previous step (mo_guess), not from RHF. At distorted (e.g. near-MECI, non-planar) geometries the RHF often
        # fails to converge while the CASSCF converges normally (12-11 C4 MECI smoke). Only the checks that concern the
        # SA-CASSCF reference itself decide.
        hc = {c['name']: c['status'] for c in build['build_health'].get('checks', [])}
        bad = [n for n, st in hc.items() if st == 'FAIL' and not (n == 'scf_converged' and guess is not None)]
        R['ignored_health_checks'] = [n for n, st in hc.items() if st == 'FAIL' and n not in bad]
        if not build['converged'] or bad:
            raise RuntimeError(f"reference build not qualified (converged={build['converged']}, failed checks={bad})")
        if mc.ncore != ncore:
            raise RuntimeError('core/active partition changed')
        # Continuity of the inactive and virtual orbitals: PySCF canonicalises
        # them at the end of every CASSCF, so their signs/mixing jump between
        # geometries and the orbital block of a warm-start response would be
        # meaningless.  Rotate them (block-wise orthogonal Procrustes) onto
        # the projected previous orbitals; energies, RDMs, the orbital
        # gradient norm and every nuclear derivative are invariant to these
        # rotations.  Active orbitals (the MPS basis) are left untouched.
        S_new = mol.intor_symmetric('int1e_ovlp')
        mo_new = np.array(mc.mo_coeff, copy=True)
        align = {}
        for name, sl in [('core', slice(0, ncore)), ('virtual', slice(ncore + ncas, mo_new.shape[1]))]:
            Cn, Cg = mo_new[:, sl], guess[:, sl]
            if Cn.shape[1] == 0:
                continue
            before = np.diag(Cn.T @ S_new @ Cg).copy()
            w, sv, vt = np.linalg.svd(Cn.T @ S_new @ Cg)
            mo_new[:, sl] = Cn @ (w @ vt)
            after = np.diag(mo_new[:, sl].T @ S_new @ Cg)
            align[name] = dict(diag_min_before=float(before.min()), diag_min_after=float(after.min()),
                               sigma_min=float(sv.min()))
        mc.mo_coeff = mo_new
        R['inactive_virtual_alignment'] = align
        driver = mc.fcisolver._driver
        kets = list(mc.fcisolver._kets)
        import block2
        energies = np.asarray(build['e_states'], dtype=float)
        # ---- continuity with the previous point ----
        signs = np.ones(a.nroots)
        if prev_tags:
            from types import SimpleNamespace
            from cross_geometry_overlap import cross_geometry_raw_overlap_matrix
            block2.Global.frame = driver.frame
            refs = [driver.load_mps(t) for t in prev_tags]
            identity = driver.get_identity_mpo()
            refobj = SimpleNamespace(_driver_su2=driver, _su2_frame=driver.frame, _state_mps=refs,
                                     _mps_overlap=lambda x, y: float(driver.expectation(x, identity, y)))
            newobj = SimpleNamespace(_driver_su2=driver, _su2_frame=driver.frame, _state_mps=kets)
            nst = min(len(refs), len(kets))
            O, s_act, transport = cross_geometry_raw_overlap_matrix(
                refobj, newobj, mol0, mol, mo0, mc.mo_coeff, ncore, ncas, nst,
                host_frame=driver.frame, tag='CONT-')
            O = np.asarray(O)
            diag = np.diag(O)
            signs[:nst] = np.where(diag < 0, -1.0, 1.0)
            R['overlap_prev_new'] = O.tolist()
            R['overlap_diag_abs'] = np.abs(diag).tolist()
            R['overlap_sigma_min'] = float(np.linalg.svd(O, compute_uv=False).min())
            R['orbital_transport'] = transport
            from scipy.optimize import linear_sum_assignment
            ii, jj = linear_sum_assignment(-np.abs(O))
            perm = np.empty(nst, dtype=int)
            perm[ii] = jj
            R['max_overlap_assignment'] = perm.tolist()
            R['root_character_swap'] = bool(np.any(perm != np.arange(nst)))
        if a.test_flip_root is not None:
            signs[a.test_flip_root] *= -1.0
            R['test_flip_root'] = a.test_flip_root
        R['root_signs_applied'] = signs.tolist()
        # ---- export roots (sign-aligned) under unique tags ----
        from mps_linear_algebra import scale_mps_exact
        block2.Global.frame = driver.frame
        tags = []
        for j, ket in enumerate(kets):
            tag = f'{a.tag}R{j}'
            if signs[j] < 0:
                scale_mps_exact(driver, ket, -1.0, tag=tag)
            else:
                cp = driver.copy_mps(ket, tag)
                cp.save_data()
            tags.append(tag)
        members = []
        for t in tags + [XSTEP]:
            members += tag_files(mpsdir, t)
        if not all(tag_files(mpsdir, t) for t in tags):
            raise RuntimeError('exported root files missing')
        tmp = out / 'reference_mps.tmp.tar.gz'
        with tarfile.open(tmp, 'w:gz', compresslevel=1) as tar:
            for m in members:
                tar.add(m, arcname=m.name, recursive=False)
        os.replace(tmp, out / 'reference_mps.tar.gz')
        np.savez(out / 'reference.npz', mo=mc.mo_coeff, e_states=energies, coords_bohr=coords,
                 atoms=np.array(atoms), ncore=mc.ncore, ncas=mc.ncas, nelecas=np.array(mc.nelecas))
        # active-space continuity vs the seed orbitals
        cross = gto.intor_cross('int1e_ovlp', mol0, mol)
        R['active_sigma_min_vs_seed'] = float(np.linalg.svd(
            mo0[:, ncore:ncore + ncas].T @ cross @ mc.mo_coeff[:, ncore:ncore + ncas], compute_uv=False).min())
        R['dense_bridge'] = DenseBridgeSentinel.report()
        result = dict(protocol='independent_pi_reference_v1', complete=True,
                      arguments=dict(state_m=a.state_m, nroots=a.nroots, seed=a.seed, orbital_tol=a.orbital_tol,
                                     sweep_tol=a.sweep_tol, threads=threads),
                      system=dict(basis='sto-3g', charge=0, spin=0),
                      build=build, reference_root_tags=tags, refpoint=str(out / 'point.json'))
        C.write_json(out / 'result.json', result)
        R.update(e_states=energies.tolist(), gap_10_eV=float((energies[1] - energies[0]) * 27.211386245988),
                 reference_root_tags=tags, archive_bytes=(out / 'reference_mps.tar.gz').stat().st_size)
        R['complete'] = True
    except BaseException as exc:  # noqa: BLE001 - always record
        R.update(error=repr(exc), traceback=traceback.format_exc())
        C.log('FAILED', repr(exc))
    finally:
        R['meter'] = meter.snap(since_last=False)
        R['peak_rss_gib'] = C.peak_rss_gib()
        C.write_json(out / 'point.json', R)
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
    if R['complete']:
        (out / 'DONE').write_text(time.strftime('%Y-%m-%dT%H:%M:%S') + '\n')
    return 0 if R['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
