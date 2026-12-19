#!/usr/bin/env python
"""SA-DMRG-CASSCF reference (engine build_robust) for the non-polyene benchmarks: LiF and [n]acenes.

Same protocol and output contract as pi_reference.py in this directory (result.json protocol
'independent_pi_reference_v1', reference.npz, initial_reference.npz, reference_mps.tar.gz), so the
engine's restore_pi_reference, prod_driver_p1.py and fci_sacasscf.py read it unchanged.  Only the
geometry and the active-orbital guess differ from pi_reference.py:

  lif   : Li at the origin, F at (0, 0, R) Angstrom.  Sigma-only active space: the highest
          --sigma-occ occupied and the lowest --sigma-vir virtual RHF orbitals of sigma symmetry
          (AO components s, pz, dz2).  Every pi orbital stays inactive, so every CAS state is
          1Sigma+ and no 1Pi state can enter the state average (the engine uses no point-group
          symmetry).  Canonical layout (no localization).
  acene : idealized planar D2h [n]acene in the xy plane, long axis x (all C-C 1.40 A, C-H 1.09 A;
          the same construction as the v1 acene inputs).  pi CAS(4n+2, 4n+2): the engine's
          select_pi_active (STO-3G) or mirror-plane parity (other bases); Boys-localized active
          orbitals ordered by centre (x, then y; centres rounded to 1e-3 bohr for a stable order).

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


def acene_geometry(n_rings, a=1.40, ch=1.09):
    """Idealized planar [n]acene in xy (Angstrom): n fused regular hexagons, C-C = a, C-H = ch."""
    h = a * np.sqrt(3.0) / 2.0
    ring_cx = [2.0 * h * k for k in range(n_rings)]
    rail_x = [-h + 2.0 * h * j for j in range(n_rings + 1)]
    carbons, bearer, centre = [], [], []
    for j, rx in enumerate(rail_x):
        outer = j == 0 or j == n_rings
        for sy in (1.0, -1.0):
            carbons.append((rx, sy * a / 2.0))
            if outer:
                bearer.append(len(carbons) - 1)
                centre.append(ring_cx[0] if j == 0 else ring_cx[-1])
    for cx in ring_cx:
        for sy in (1.0, -1.0):
            carbons.append((cx, sy * a))
            bearer.append(len(carbons) - 1)
            centre.append(cx)
    hyd = []
    for i, cx in zip(bearer, centre):
        x, y = carbons[i]
        d = np.array([x - cx, y])
        d /= np.linalg.norm(d)
        hyd.append((x + ch * d[0], y + ch * d[1]))
    atoms = ['C'] * len(carbons) + ['H'] * len(hyd)
    xyz = np.array([(x, y, 0.0) for x, y in carbons + hyd])
    nC, nH = 4 * n_rings + 2, 2 * n_rings + 4
    if atoms.count('C') != nC or atoms.count('H') != nH:
        raise RuntimeError('acene composition')
    for i in range(nC):
        for j in range(i + 1, nC):
            d = np.linalg.norm(xyz[i] - xyz[j])
            if d < 1.6 and abs(d - a) > 1e-9:
                raise RuntimeError('acene C-C bond length')
    return atoms, xyz


def select_sigma(mol, mf, nocc, nvir):
    """Sigma-only active space of a linear molecule on z: highest nocc occupied + lowest nvir virtual sigma MOs."""
    lab = mol.ao_labels(fmt=False)
    sig = [i for i, t in enumerate(lab) if t[3] in ('', 'z', 'z^2')]
    coords = mol.atom_coords()
    if np.max(np.abs(coords[:, :2])) > 1e-10:
        raise RuntimeError('molecule is not on the z axis')
    S, mo = mf.get_ovlp(), mf.mo_coeff
    pop = np.einsum('ai,ai->i', mo[sig], (S @ mo)[sig])
    purity = float(np.max(np.minimum(np.abs(pop), np.abs(1 - pop))))
    if purity > 1e-6:
        raise RuntimeError(f'MOs are not pure sigma/pi (max mixing {purity:.2e})')
    order = list(np.argsort(mf.mo_energy, kind='stable'))
    occ = mf.mo_occ > 0
    osig = [i for i in order if occ[i] and pop[i] > 0.5]
    vsig = [i for i in order if not occ[i] and pop[i] > 0.5]
    if len(osig) < nocc or len(vsig) < nvir:
        raise RuntimeError('not enough sigma orbitals')
    act = sorted(osig[len(osig) - nocc:] + vsig[:nvir], key=lambda i: mf.mo_energy[i])
    core = [i for i in order if occ[i] and i not in act]
    rest = [i for i in order if not occ[i] and i not in act]
    if len(core) != (mol.nelectron - 2 * nocc) // 2:
        raise RuntimeError('core count mismatch')
    ao_pop = {}
    for i in act:
        w = mo[:, i] * (S @ mo[:, i])
        ao_pop[str(i)] = {f'{t[1]} {t[2]}{t[3]}': round(float(w[k]), 4) for k, t in enumerate(lab) if abs(w[k]) > 0.05}
    info = dict(method='sigma-only: highest occupied + lowest virtual sigma RHF MOs (s, pz, dz2 components)',
                sigma_occ=nocc, sigma_vir=nvir, max_sigma_pi_mixing=purity,
                active_mo_energies=[float(mf.mo_energy[i]) for i in act], active_ao_populations=ao_pop,
                n_sigma_occupied=len(osig), n_pi_or_other_occupied=int(occ.sum()) - len(osig))
    return nocc + nvir, 2 * nocc, mo[:, core + act + rest], info


def check_exported_roots(mc, copies, energy_tol=1e-8):
    """Run the checks of the engine's restore_pi_reference on the exported root copies.

    Root overlaps <= 1e-6 and unit norms (reference_stationarity.certify_stored_mps_roots, as in the
    restore) and energy identity <= 1e-8 against mc.e_states with the MPO rebuilt from mc.mo_coeff,
    so that a reference the restore would reject stops here, before any downstream step starts.
    """
    from pyscf import ao2mo
    from reference_stationarity import certify_stored_mps_roots
    drv = mc.fcisolver._driver
    try:
        chk = certify_stored_mps_roots(drv, copies, expected_sites=mc.ncas, expected_target=drv.target)
        out = dict(orthogonality_error=chk['orthogonality_error'], norm_error=chk['norm_error'],
                   orthogonality_tolerance=chk['orthogonality_tolerance'], norm_tolerance=chk['norm_tolerance'])
        h1, ecore = mc.get_h1eff(mc.mo_coeff)
        mpo = drv.get_qc_mpo(h1, ao2mo.restore(1, mc.get_h2eff(mc.mo_coeff), mc.ncas), ecore=float(ecore), iprint=0)
        e = [float(drv.expectation(drv.copy_mps(k, f'EXPCHECK-B{i}'), mpo, drv.copy_mps(k, f'EXPCHECK-K{i}'),
                                   iprint=0)) / float(n) for i, (k, n) in enumerate(zip(copies, chk['norms']))]
        out.update(energies_Eh=e, energy_tolerance_Eh=energy_tol,
                   max_energy_identity_error_Eh=float(np.max(np.abs(np.asarray(e) - np.asarray(mc.e_states)))))
        out['passed'] = bool(out['max_energy_identity_error_Eh'] <= energy_tol)
    except Exception as exc:
        out = dict(passed=False, error=repr(exc))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--system', choices=['lif', 'acene'], required=True)
    ap.add_argument('--R', type=float, default=None, help='Li-F distance in Angstrom (lif)')
    ap.add_argument('--rings', type=int, default=3, help='number of rings (acene)')
    ap.add_argument('--sigma-occ', type=int, default=1, help='occupied sigma MOs in the active space (lif)')
    ap.add_argument('--sigma-vir', type=int, default=1, help='virtual sigma MOs in the active space (lif)')
    ap.add_argument('--basis', default='sto-3g')
    ap.add_argument('--layout', choices=['canonical', 'localized'], default=None,
                    help='default: canonical (lif), localized (acene)')
    ap.add_argument('--state-m', type=int, default=256)
    ap.add_argument('--nroots', type=int, default=3)
    ap.add_argument('--seed', type=int, default=20260909)
    ap.add_argument('--threads', type=int, default=None)
    ap.add_argument('--stack-mb', type=int, default=8000)
    ap.add_argument('--orbital-tol', type=float, default=1e-7)
    ap.add_argument('--fallback-orbital-tol', type=float, nargs='*', default=None,
                    help='if the build at --orbital-tol fails qualification, rebuild at these tolerances in turn')
    ap.add_argument('--sweep-tol', type=float, default=1e-10)
    ap.add_argument('--davidson-tol', type=float, default=None)
    ap.add_argument('--orthogonal-polish-sweeps', type=int, default=0,
                    help="engine option MPSAsFCISolver(orthogonal_polish_sweeps=N): after each state-specific root "
                         "refinement, up to N one-site sweeps in block2's orthogonal state-specific mode (no penalty "
                         "weight), so that roots stored at a truncated state M pass the restore overlap check "
                         "(<= 1e-6); 0 = off (engine default)")
    ap.add_argument('--min-scratch-gib', type=float, default=5.0)
    ap.add_argument('--engine', type=Path, default=C.ENGINE)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.system == 'lif' and args.R is None:
        ap.error('--R is required for lif')
    layout = args.layout or ('canonical' if args.system == 'lif' else 'localized')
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
              'arguments': dict(system=args.system, R_angstrom=args.R, rings=args.rings, sigma_occ=args.sigma_occ,
                                sigma_vir=args.sigma_vir, layout=layout, state_m=args.state_m, nroots=args.nroots,
                                seed=args.seed, threads=threads, stack_mb=args.stack_mb, orbital_tol=args.orbital_tol,
                                sweep_tol=args.sweep_tol, davidson_tol=args.davidson_tol, basis=args.basis,
                                out=str(out)),
              'system': {'basis': args.basis, 'charge': 0, 'spin': 0},
              'tool': 'extra_20261216 tools/gen_reference.py (engine build_robust; reference-only)',
              'complete': False, 'pass': False, 'records': []}
    meter = C.Meter()
    scratch = None

    def save():
        result['wall_s'] = meter.elapsed()
        result['max_rss_KiB'] = int(C.peak_rss_gib() * 1024 ** 2)
        C.write_json(rfile, result)
    try:
        C.import_engine(args.engine)
        result['arguments']['orthogonal_polish_sweeps'] = int(args.orthogonal_polish_sweeps)
        if args.orthogonal_polish_sweeps:
            import fd_validation as fdv  # build_robust copies its MPSAsFCISolver settings from this dict
            fdv.DEFAULT_SOLVER_CFG['orthogonal_polish_sweeps'] = int(args.orthogonal_polish_sweeps)
        sys.path.insert(0, str(Path(args.engine) / 'benchmarks/large_active_space'))
        result['engine'] = C.engine_identity(args.engine, verify_manifest=False)
        result['commit'] = result['engine'].get('commit')
        result['runtime'] = C.runtime_identity()
        scratch, result['scratch'] = C.make_scratch(args.min_scratch_gib, prefix='extra-ref-')
        os.environ['PYSCF_TMPDIR'] = str(scratch)
        save()
        from pyscf import gto, scf, lo, lib
        import pyscf
        import scipy
        lib.num_threads(threads)
        from certified_engine import build_robust
        from fci_free_guard import DenseBridgeSentinel
        if args.system == 'lif':
            geom = [('Li', (0.0, 0.0, 0.0)), ('F', (0.0, 0.0, float(args.R)))]
        else:
            at, xyz = acene_geometry(args.rings)
            geom = [(a, tuple(map(float, r))) for a, r in zip(at, xyz)]
        atoms = [a for a, _ in geom]
        coords = np.array([r for _, r in geom]) * ANG
        result['geometry_angstrom'] = [[a, *map(float, r)] for a, r in geom]
        mol = gto.M(atom=geom, basis=args.basis, spin=0, verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1e-12)
        if not mf.converged:
            raise RuntimeError('Initial RHF failed')
        result['nao'] = int(mol.nao)
        result['rhf_energy'] = float(mf.e_tot)
        if args.system == 'lif':
            ncas, nelecas, mo, sel = select_sigma(mol, mf, args.sigma_occ, args.sigma_vir)
            result['active_selection'] = sel
        else:
            n_pi = 4 * args.rings + 2
            if args.basis.lower().replace('-', '') == 'sto3g':
                from run_polyene_beyond_fci import select_pi_active
                ncas, nelecas, mo = select_pi_active(mol, mf, n_pi)
                result['active_selection'] = 'engine select_pi_active (C-pz Mulliken > 0.5)'
            else:
                from pi_reference import select_pi_parity
                ncas, nelecas, mo, sel = select_pi_parity(mol, mf, n_pi)
                result['active_selection'] = dict(method='mirror-plane parity: all occupied pi + lowest n/2 virtual pi', **sel)
        nc = (mol.nelectron - nelecas) // 2
        before = mo[:, nc:nc + ncas].copy()
        if layout == 'localized':
            loc = lo.Boys(mol, before)
            loc.conv_tol = 1e-10
            active = loc.kernel()
            rao = mol.intor('int1e_r', comp=3)
            centers = np.round(np.einsum('pi,xpq,qi->ix', active, rao, active), 3)
            order = np.lexsort((centers[:, 2], centers[:, 1], centers[:, 0]))
            mo[:, nc:nc + ncas] = active[:, order]
            result['active_centres_bohr'] = centers[order].tolist()
        ov = before.T @ mol.intor('int1e_ovlp') @ mo[:, nc:nc + ncas]
        result['initial_active_projector_sigma_min'] = float(np.linalg.svd(ov, compute_uv=False).min())
        if result['initial_active_projector_sigma_min'] < 1 - 1e-8:
            raise RuntimeError('Localization changed active subspace')
        np.savez(out / 'initial_reference.npz', mo=mo, coords_bohr=coords, atoms=np.array(atoms))
        result['software'] = {'pyscf': pyscf.__version__, 'numpy': np.__version__, 'scipy': scipy.__version__}
        C.log('Starting native SA-DMRG-CASSCF build', args.system, args.basis, f'CAS({nelecas},{ncas})', 'nao', mol.nao)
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
            tags, copies = [], []
            for i, ket in enumerate(mc.fcisolver._kets):
                tag = f'REFROOT{i}'
                copied = mc.fcisolver._driver.copy_mps(ket, tag)
                copied.save_data()
                tags.append(tag)
                copies.append(copied)
            result['reference_root_tags'] = tags
            result['exported_root_check'] = check_exported_roots(mc, copies)
            rep = getattr(mc.fcisolver, '_root_polish_report', None)
            if rep:
                result['root_polish'] = {k: rep.get(k) for k in (
                    'method', 'bond_dim', 'max_sweeps', 'norm_error', 'orthogonality_error',
                    'projected_eigen_residual_Eh', 'scope')}
        np.savez(out / 'reference.npz', mo=mc.mo_coeff, e_states=mc.e_states, coords_bohr=coords,
                 atoms=np.array(atoms), ncore=mc.ncore, ncas=mc.ncas, nelecas=mc.nelecas)
        save()
        if not build['converged'] or build['build_health']['overall'] == 'FAIL':
            raise RuntimeError('Reference failed qualification')
        if not result['exported_root_check'].get('passed'):
            raise RuntimeError(f"Exported roots fail the restore checks: {result['exported_root_check']}")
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
