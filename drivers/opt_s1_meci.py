#!/usr/bin/env python
"""Restartable S0 minimum -> S1 (2 1Ag) minimum -> S1/S0 MECI driver.

Electronic structure per point: tools/elec.py (warm-started SA-DMRG-CASSCF
reference + production MPS response solves through prod_driver.py).

Minimisations (phases S0MIN, S1MIN): quasi-Newton in Cartesian coordinates,
rigid translations/rotations projected out, RFO step with an adaptive trust
radius, BFGS Hessian update, initial Hessian = RHF/STO-3G analytic Hessian at
the phase's first geometry (eigenvalues clamped to [0.02, 5] Eh/Bohr^2).
Planar (xy) constraint by default, as in Hu & Chan JCTC 2015: z displacements
are projected out; the out-of-plane gradient is logged (zero by symmetry at a
planar geometry).

MECI (phase MECI): composed-step gradient projection (Bearpark, Robb &
Schlegel, CPL 1994; composed-step variant of Sicilia, Bearpark, Blancafort &
Robb, JCTC 2008).  Branching plane from g1 - g0 and the S0/S1 NAC h (needs
g0, g1, h only, so the SA-2 model suffices):
    x = P(g1 - g0)/|.|,  y = orthonormalised P h,  P_seam = P - xx^T - yy^T
    step = -(E1 - E0)/|g1 - g0| x          (Newton step on the gap)
         + RFO step on P_seam (g0 + g1)/2   (BFGS Hessian, seam subspace)
Default: full 3N Cartesian space (non-planar allowed), started from the S1
minimum plus a small seeded out-of-plane perturbation so that a symmetry-
breaking path is not excluded by construction (--meci-planar keeps it planar).

Restart: everything is on disk (opt_state.json/.npz + steps/<phase>_<k>/);
rerunning the same command continues where it stopped.  On the wall-limit
signal (SIGUSR1) the driver stops cleanly and saves its state.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import geo_common as G  # noqa: E402
import elec as E  # noqa: E402
import numpy as np  # noqa: E402

C = G.C
NEED = {'S0MIN': ['g0'], 'S1MIN': ['g1'], 'MECI': ['g0', 'g1', 'nac']}


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--start-ref', type=Path, required=True,
                   help='reference dir providing the start geometry and seed orbitals (e.g. inputs/C16/mps)')
    p.add_argument('--phases', default='S0MIN,S1MIN,MECI')
    p.add_argument('--nroots', type=int, default=2)
    p.add_argument('--state-m', type=int, default=256)
    p.add_argument('--mz', type=int, default=1024)
    p.add_argument('--tol', type=float, default=1e-5)
    p.add_argument('--accept-tol', type=float, default=1e-4)
    p.add_argument('--max-iter', type=int, default=6)
    p.add_argument('--hard-tol', type=float, default=1e-3,
                   help='largest true residual accepted after a derivative-converged stop or after the last attempt')
    p.add_argument('--deriv-tol', type=float, default=None,
                   help='also stop a response when its derivative changes by < this between iterates (see elec.py)')
    p.add_argument('--threads', type=int, default=None)
    p.add_argument('--sequential', action='store_true', help='run the response solves of a point one by one')
    p.add_argument('--stack-ref', type=int, default=12000)
    p.add_argument('--stack-resp', type=int, default=16000)
    p.add_argument('--min-scratch-resp', type=float, default=15.0)
    p.add_argument('--warm-max-disp', type=float, default=0.1,
                   help='warm-start responses from the previous point only if it is closer than this (Bohr, norm)')
    p.add_argument('--fci-check', action='store_true')
    p.add_argument('--max-steps', default='S0MIN:30,S1MIN:40,MECI:50')
    p.add_argument('--trust', type=float, default=0.3, help='initial trust radius (Bohr, full-vector norm)')
    p.add_argument('--trust-max', type=float, default=0.6)
    p.add_argument('--fmax', type=float, default=4.5e-4)
    p.add_argument('--frms', type=float, default=3.0e-4)
    p.add_argument('--smax', type=float, default=1.8e-3)
    p.add_argument('--srms', type=float, default=1.2e-3)
    p.add_argument('--gap-tol', type=float, default=5e-4, help='MECI: E1-E0 convergence (Eh)')
    p.add_argument('--no-planar', action='store_true', help='minimisations in full 3N space')
    p.add_argument('--meci-planar', action='store_true')
    p.add_argument('--meci-z-noise', type=float, default=0.02, help='rms out-of-plane perturbation (Bohr)')
    p.add_argument('--meci-gap-trust', type=float, default=0.3)
    p.add_argument('--walltime-s', type=float, default=None)
    p.add_argument('--stop-after-points', type=int, default=None, help='testing: stop after N new points')
    return p.parse_args()


class Driver:
    def __init__(self, a):
        self.a = a
        self.out = a.out
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / 'steps').mkdir(exist_ok=True)
        self.ctl = G.Control(a.walltime_s, run_dir=a.out)
        threads = C.thread_count(a.threads)
        self.el = E.Elec(self.ctl, nroots=a.nroots, state_m=a.state_m, mz=a.mz, tol=a.tol,
                         accept_tol=a.accept_tol, max_iter=a.max_iter, threads=threads,
                         parallel=not a.sequential, stack_ref=a.stack_ref, stack_resp=a.stack_resp,
                         min_scratch_resp=a.min_scratch_resp, fci_check=a.fci_check, guess_ref=a.start_ref,
                         warm_max_disp=a.warm_max_disp, deriv_tol=a.deriv_tol, hard_tol=a.hard_tol)
        self.threads = threads
        self.phases = a.phases.split(',')
        self.maxsteps = {k: int(v) for k, v in (x.split(':') for x in a.max_steps.split(','))}
        self.sfile = self.out / 'opt_state.json'
        self.afile = self.out / 'opt_state.npz'
        self.new_points = 0

    # ---------------------------------------------------------- state I/O
    def load(self):
        st = G.load_json(self.sfile)
        if st is None:
            with np.load(self.a.start_ref / 'reference.npz', allow_pickle=False) as z:
                atoms = [str(x) for x in z['atoms'].tolist()]
                x = np.array(z['coords_bohr'], dtype=float).ravel()
            st = dict(atoms=atoms, phase_index=0, k=0, trust=self.a.trust, prev_ref=None, warm={},
                      history=[], phase_results={}, complete=False, created=time.strftime('%Y-%m-%dT%H:%M:%S'),
                      settings={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(self.a).items()})
            arr = dict(x=x)
            self.save(st, arr)
        with np.load(self.afile, allow_pickle=False) as z:
            arr = {k: np.array(z[k]) for k in z.files}
        return st, arr

    def save(self, st, arr):
        G.save_npz_atomic(self.afile, **arr)
        C.write_json(self.sfile, st)

    # ---------------------------------------------------------- helpers
    def projector(self, x, phase):
        planar = (phase != 'MECI' and not self.a.no_planar) or (phase == 'MECI' and self.a.meci_planar)
        return G.internal_projector(x.reshape(-1, 3), planar=planar), planar

    def init_hessian(self, atoms, x):
        C.log('computing RHF/STO-3G model Hessian')
        return G.model_hessian_rhf(atoms, x.reshape(-1, 3), threads=self.threads)

    def compute(self, st, phase, k, x, need):
        stepdir = self.out / 'steps' / f'{phase}_{k:03d}'
        tag = f'{phase[:2]}{k:03d}'
        prev = Path(st['prev_ref']) if st['prev_ref'] else None
        warm = {q: w for q, w in st['warm'].items() if q in need}
        res = self.el.point(stepdir, tag, st['atoms'], x.reshape(-1, 3), prev, need, warm)
        return res, stepdir

    def after_point(self, st, res, stepdir, need):
        st['prev_ref'] = res['ref']
        st['warm'] = {q: w for q, w in E.Elec.warm_out(res).items() if w}
        self.new_points += 1
        done = [self.out / 'steps' / h['step'] for h in st['history'][:-2]]
        E.prune_checkpoints(done, list(st['warm'].values()))

    # ---------------------------------------------------------- phases
    def run(self):
        st, arr = self.load()
        while st['phase_index'] < len(self.phases):
            phase = self.phases[st['phase_index']]
            if phase == 'MECI':
                finished = self.meci(st, arr)
            else:
                finished = self.minimise(st, arr, phase)
            if not finished:
                return False
            st['phase_index'] += 1
            st['k'] = 0
            st['trust'] = self.a.trust
            for key in ['H', 'x_prev', 'g_prev', 'e_prev', 'pred_prev']:
                arr.pop(key, None)
            self.save(st, arr)
        st['complete'] = True
        self.save(st, arr)
        self.report(st)
        return True

    def stop_check(self, st, arr):
        if self.ctl.stopping:
            return True
        if self.a.stop_after_points is not None and self.new_points >= self.a.stop_after_points:
            C.log('stop-after-points reached (test mode)')
            return True
        rem = self.ctl.remaining()
        walls = [h.get('point_wall_s') or 0 for h in st['history'][-3:]]
        if rem is not None and walls and rem < 0.5 * max(walls):
            C.log(f'remaining {rem:.0f}s < half a point ({max(walls):.0f}s): stopping for restart')
            self.ctl.sig = self.ctl.sig or 10
            return True
        return False

    def minimise(self, st, arr, phase):
        a = self.a
        state = 0 if phase == 'S0MIN' else 1
        q = 'g0' if state == 0 else 'g1'
        atoms = st['atoms']
        while True:
            if self.stop_check(st, arr):
                return False
            k = st['k']
            x = arr['x']
            P, planar = self.projector(x, phase)
            if 'H' not in arr:
                arr['H'] = self.init_hessian(atoms, x)
                self.save(st, arr)
            t0 = time.monotonic()
            res, stepdir = self.compute(st, phase, k, x, NEED[phase])
            e, g = float(res['e'][state]), res['arrays'][q].ravel()
            gp = P @ g
            rec = dict(phase=phase, k=k, step=stepdir.name, e_states=res['e_states'], energy=e,
                       gap_eV=float((res['e'][1] - res['e'][0]) * 27.211386245988),
                       grad_max=float(np.max(np.abs(gp))), grad_rms=float(np.sqrt(np.mean(gp ** 2))),
                       grad_out_of_plane_max=float(np.max(np.abs(g.reshape(-1, 3)[:, 2]))),
                       residuals={k2: v['residual'] for k2, v in res['quantities'].items()},
                       iterations={k2: v['iterations'] for k2, v in res['quantities'].items()},
                       initial_residuals={k2: v['initial_residual'] for k2, v in res['quantities'].items()},
                       overlap_diag_abs=res.get('overlap_diag_abs'), trust=st['trust'],
                       geometry=G.geometry_summary(atoms, x.reshape(-1, 3)),
                       point_wall_s=time.monotonic() - t0, fci_check=res.get('fci_check'))
            # trust radius / BFGS from the previous point of this phase
            if 'x_prev' in arr:
                de = e - float(arr['e_prev'])
                pred = float(arr['pred_prev'])
                ratio = de / pred if abs(pred) > 1e-12 else 1.0
                s = x - arr['x_prev']
                rec.update(delta_e=de, predicted_delta_e=pred, ratio=ratio)
                arr['H'], upd = G.bfgs_update(arr['H'], s, g - arr['g_prev'], P)
                rec['bfgs_updated'] = upd
                sn = np.linalg.norm(s)
                if ratio < 0.25 or de > 1e-6:
                    st['trust'] = max(0.25 * sn if de > 1e-6 else 0.5 * sn, 0.02)
                elif ratio > 0.75 and sn > 0.8 * st['trust']:
                    st['trust'] = min(2.0 * st['trust'], a.trust_max)
                if de > 1e-6 and ratio < 0:
                    # reject: return to the previous geometry with a smaller step
                    rec['rejected'] = True
                    st['history'].append(rec)
                    xp, gprev = arr['x_prev'], arr['g_prev']
                    Hreg = G.regularize_hessian(arr['H'], P)
                    step, pred2 = G.rfo_step(gprev, Hreg, P, st['trust'])
                    arr['x'] = xp + step
                    arr['pred_prev'] = np.array(pred2)
                    st['k'] = k + 1
                    self.after_point(st, res, stepdir, NEED[phase])
                    self.save(st, arr)
                    C.log(f'{phase} k={k}: E={e:.10f} rose by {de:.2e} (pred {pred:.2e}); step rejected, '
                          f'trust={st["trust"]:.3f}')
                    continue
            Hreg = G.regularize_hessian(arr['H'], P)
            step, pred = G.rfo_step(g, Hreg, P, st['trust'])
            smax, srms = float(np.max(np.abs(step))), float(np.sqrt(np.mean(step ** 2)))
            rec.update(step_max=smax, step_rms=srms, predicted_next=pred)
            conv = (rec['grad_max'] < a.fmax and rec['grad_rms'] < a.frms and
                    (smax < a.smax and srms < a.srms or abs(rec.get('delta_e', 1.0)) < 1e-6))
            rec['converged'] = conv
            st['history'].append(rec)
            self.after_point(st, res, stepdir, NEED[phase])
            C.log(f'{phase} k={k}: E={e:.10f} gap={rec["gap_eV"]:.4f} eV |g|max={rec["grad_max"]:.2e} '
                  f'rms={rec["grad_rms"]:.2e} step={smax:.2e} trust={st["trust"]:.3f} '
                  f'r={rec["residuals"]} wall={rec["point_wall_s"]:.0f}s')
            if conv or k + 1 >= self.maxsteps[phase]:
                st['phase_results'][phase] = dict(converged=bool(conv), k=k, step=stepdir.name, energy=e,
                                                  e_states=res['e_states'], coords_bohr=x.tolist(),
                                                  geometry=rec['geometry'], ref=res['ref'])
                (self.out / f'{phase}.xyz').write_text(G.xyz_block(atoms, x.reshape(-1, 3),
                                                       f'{phase} E={e:.10f} converged={conv}'))
                if phase == 'S1MIN' and 'MECI' in self.phases:
                    arr['H_s1'] = arr['H'].copy()
                self.save(st, arr)
                return True
            arr['x_prev'], arr['g_prev'], arr['e_prev'] = x.copy(), g.copy(), np.array(e)
            arr['pred_prev'] = np.array(pred)
            arr['x'] = x + step
            st['k'] = k + 1
            self.save(st, arr)

    def meci(self, st, arr):
        a = self.a
        atoms = st['atoms']
        if st['k'] == 0 and 'meci_started' not in st:
            x = arr['x'].reshape(-1, 3).copy()
            if not a.meci_planar and a.meci_z_noise > 0:
                rng = np.random.default_rng(20261211)
                dz = rng.standard_normal(len(x))
                dz -= dz.mean()
                dz *= a.meci_z_noise / np.sqrt(np.mean(dz ** 2))
                x[:, 2] += dz
            arr['x'] = x.ravel()
            arr['H'] = arr['H_s1'] if 'H_s1' in arr else self.init_hessian(atoms, arr['x'])
            st['meci_started'] = True
            self.save(st, arr)
        while True:
            if self.stop_check(st, arr):
                return False
            k = st['k']
            x = arr['x']
            Pint, planar = self.projector(x, 'MECI')
            t0 = time.monotonic()
            res, stepdir = self.compute(st, 'MECI', k, x, NEED['MECI'])
            e0, e1 = float(res['e'][0]), float(res['e'][1])
            g0, g1, h = (res['arrays'][q].ravel() for q in ('g0', 'g1', 'nac'))
            gap = e1 - e0
            xv = Pint @ (g1 - g0)
            xn = float(np.linalg.norm(xv))
            xh = xv / xn
            yv = Pint @ h
            yv = yv - (yv @ xh) * xh
            yn = float(np.linalg.norm(yv))
            yh = yv / yn if yn > 1e-12 else np.zeros_like(yv)
            Ps = Pint - np.outer(xh, xh) - np.outer(yh, yh)
            gm = 0.5 * (g0 + g1)
            gp = Ps @ gm
            em = 0.5 * (e0 + e1)
            rec = dict(phase='MECI', k=k, step=stepdir.name, e_states=res['e_states'], gap=gap,
                       gap_eV=gap * 27.211386245988, e_mean=em, grad_diff_norm=xn,
                       nac_norm=float(np.linalg.norm(h)), nac_perp_norm=yn,
                       seam_grad_max=float(np.max(np.abs(gp))),
                       seam_grad_rms=float(np.sqrt(np.mean(gp ** 2))),
                       residuals={q: v['residual'] for q, v in res['quantities'].items()},
                       iterations={q: v['iterations'] for q, v in res['quantities'].items()},
                       initial_residuals={q: v['initial_residual'] for q, v in res['quantities'].items()},
                       overlap_diag_abs=res.get('overlap_diag_abs'), trust=st['trust'],
                       geometry=G.geometry_summary(atoms, x.reshape(-1, 3)),
                       point_wall_s=time.monotonic() - t0, fci_check=res.get('fci_check'))
            if 'x_prev' in arr:
                s = x - arr['x_prev']
                arr['H'], upd = G.bfgs_update(arr['H'], s, gm - arr['g_prev'], Ps)
                rec['bfgs_updated'] = upd
                de = em - float(arr['e_prev'])
                rec['delta_e_mean'] = de
                if de > 1e-3 and gap > float(arr['gap_prev']) * 0.9:
                    st['trust'] = max(0.5 * st['trust'], 0.03)
                elif de < 0:
                    st['trust'] = min(1.2 * st['trust'], a.trust_max)
            s_gap = -(gap / xn) * xh
            ng = np.linalg.norm(s_gap)
            if ng > a.meci_gap_trust:
                s_gap *= a.meci_gap_trust / ng
            Hreg = G.regularize_hessian(arr['H'], Ps)
            s_seam, pred = G.rfo_step(gm, Hreg, Ps, st['trust'])
            step = s_gap + s_seam
            smax = float(np.max(np.abs(step)))
            rec.update(step_gap_norm=float(np.linalg.norm(s_gap)), step_seam_norm=float(np.linalg.norm(s_seam)),
                       step_max=smax)
            conv = (abs(gap) < a.gap_tol and rec['seam_grad_max'] < a.fmax and rec['seam_grad_rms'] < a.frms) or \
                   (abs(gap) < a.gap_tol and smax < a.smax)
            rec['converged'] = bool(conv)
            st['history'].append(rec)
            self.after_point(st, res, stepdir, NEED['MECI'])
            C.log(f'MECI k={k}: E0={e0:.10f} E1={e1:.10f} gap={gap:.2e} Eh |x|={xn:.3e} |h|={rec["nac_norm"]:.3e} '
                  f'seam|g|max={rec["seam_grad_max"]:.2e} step={smax:.2e} trust={st["trust"]:.3f} '
                  f'plane_max={rec["geometry"]["plane_max_bohr"]:.3f} r={rec["residuals"]} '
                  f'wall={rec["point_wall_s"]:.0f}s')
            if conv or k + 1 >= self.maxsteps['MECI']:
                st['phase_results']['MECI'] = dict(converged=bool(conv), k=k, step=stepdir.name, e_states=res['e_states'],
                                                   gap=gap, coords_bohr=x.tolist(), geometry=rec['geometry'],
                                                   ref=res['ref'], branching_x=xh.tolist(), branching_y=yh.tolist())
                (self.out / 'MECI.xyz').write_text(G.xyz_block(atoms, x.reshape(-1, 3),
                                                   f'MECI E0={e0:.10f} E1={e1:.10f} converged={conv}'))
                self.save(st, arr)
                return True
            arr['x_prev'], arr['g_prev'], arr['e_prev'] = x.copy(), gm.copy(), np.array(em)
            arr['gap_prev'] = np.array(gap)
            arr['x'] = x + step
            st['k'] = k + 1
            self.save(st, arr)

    def report(self, st):
        rows = []
        for ph, r in st['phase_results'].items():
            rows.append(dict(phase=ph, converged=r['converged'], steps=r['k'] + 1, e_states=r['e_states'],
                             central_bond=r['geometry']['central_bond_angstrom'],
                             bla_delta=r['geometry']['bla_delta_angstrom'],
                             plane_max_bohr=r['geometry']['plane_max_bohr']))
        C.write_json(self.out / 'SUMMARY.json', dict(phases=rows, history_len=len(st['history'])))


def main():
    a = parse()
    d = Driver(a)
    rc, ok = 1, False
    try:
        ok = d.run()
        rc = 0
    except E.Incomplete as exc:
        C.log('incomplete:', exc)
        rc = 0
    except Exception as exc:  # noqa: BLE001
        C.log('FAILED', repr(exc))
        traceback.print_exc()
        (a.out / 'FAILED').write_text(traceback.format_exc())
        return 1
    rem = d.ctl.remaining()
    if not ok and (d.ctl.sig == 10 or (rem is not None and rem < 3600)):  # wall-limit stop, not SIGTERM/test stop
        C.log('Restart with the same output directory to continue.')
    C.log('complete' if ok else 'stopped (restartable)')
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
