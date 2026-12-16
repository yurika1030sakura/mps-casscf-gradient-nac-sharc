#!/usr/bin/env python
"""Restartable adiabatic S1 trajectory (velocity Verlet) with analytic SA-DMRG-
CASSCF gradients and S0/S1 NACs (SHARC is not installed on the cluster; this
is a minimal driver making the same electronic calls as the optimiser, via
tools/elec.py).

  x(t+dt) = x + v dt + a dt^2/2,  a = -g_S1/m;  v(t+dt) = v + (a + a') dt/2
  start: --start-ref geometry (default: the paper's C16 reference geometry =
  Franck-Condon point), zero initial velocities (no Wigner sampling).
Per step: E0, E1, kinetic energy, E_tot = E1 + T (conservation monitor),
S1-S0 gap, |NAC|, v.NAC, state overlaps with the previous step, geometry
summary (BLA delta_n, planarity).  Electronic amplitudes are propagated
passively in the adiabatic S0/S1 basis (i dc/dt = E c - i T c, T_01 = v.d_01,
linear interpolation over the step, 200 sub-steps); the Tully fewest-switches
S1->S0 hopping probability per step is reported, no hop is executed.

Restart: traj_state.json/.npz + steps/t<n>/; rerun the same command.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import geo_common as G  # noqa: E402
import elec as E  # noqa: E402
import numpy as np  # noqa: E402
from scipy.linalg import expm  # noqa: E402

C = G.C


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--start-ref', type=Path, required=True)
    p.add_argument('--nsteps', type=int, default=40)
    p.add_argument('--dt-fs', type=float, default=0.5)
    p.add_argument('--state', type=int, default=1)
    p.add_argument('--nac-every', type=int, default=1, help='compute the S0/S1 NAC every k steps (0 = never)')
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
    p.add_argument('--sequential', action='store_true')
    p.add_argument('--stack-ref', type=int, default=12000)
    p.add_argument('--stack-resp', type=int, default=16000)
    p.add_argument('--min-scratch-resp', type=float, default=15.0)
    p.add_argument('--warm-max-disp', type=float, default=0.1,
                   help='warm-start responses from the previous point only if it is closer than this (Bohr, norm)')
    p.add_argument('--fci-check-every', type=int, default=0)
    p.add_argument('--walltime-s', type=float, default=None)
    p.add_argument('--stop-after-points', type=int, default=None)
    return p.parse_args()


def propagate_amplitudes(c, e_a, e_b, t_a, t_b, dt, nsub=200):
    """Adiabatic 2-state TDSE over one nuclear step, E and T = v.d linearly
    interpolated; returns (c_new, accumulated FSSH S1->S0 probability)."""
    h = dt / nsub
    p_hop = 0.0
    for i in range(nsub):
        f = (i + 0.5) / nsub
        e = (1 - f) * np.asarray(e_a) + f * np.asarray(e_b)
        t = (1 - f) * t_a + f * t_b
        e = e - e.mean()  # global phase only
        Hm = np.array([[e[0], 0.0], [0.0, e[1]]], dtype=complex) - 1j * np.array([[0.0, t], [-t, 0.0]])
        # Tully: g_{1->0} = dt * (-2 Re(c0^* c1 T_01)) / |c1|^2 (T_01 = v.d_01, d_10 = -d_01)
        if abs(c[1]) > 1e-12:
            p_hop += h * max(0.0, -2.0 * float(np.real(np.conj(c[0]) * c[1] * t))) / float(abs(c[1]) ** 2)
        c = expm(-1j * h * Hm) @ c
    return c, p_hop


def main():
    a = parse()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / 'steps').mkdir(exist_ok=True)
    ctl = G.Control(a.walltime_s, run_dir=out)
    threads = C.thread_count(a.threads)
    el = E.Elec(ctl, nroots=a.nroots, state_m=a.state_m, mz=a.mz, tol=a.tol, accept_tol=a.accept_tol,
                max_iter=a.max_iter, threads=threads, parallel=not a.sequential, stack_ref=a.stack_ref,
                stack_resp=a.stack_resp, min_scratch_resp=a.min_scratch_resp, guess_ref=a.start_ref,
                warm_max_disp=a.warm_max_disp, deriv_tol=a.deriv_tol, hard_tol=a.hard_tol)
    sfile, afile = out / 'traj_state.json', out / 'traj_state.npz'
    dt = a.dt_fs * G.FS_AU
    qs = f'g{a.state}'
    st = G.load_json(sfile)
    if st is None:
        with np.load(a.start_ref / 'reference.npz', allow_pickle=False) as z:
            atoms = [str(x) for x in z['atoms'].tolist()]
            x0 = np.array(z['coords_bohr'], dtype=float)
        st = dict(atoms=atoms, n=-1, prev_ref=None, warm={}, rows=[], complete=False,
                  initial_velocities='zero (no Wigner sampling)', dt_fs=a.dt_fs, state=a.state,
                  settings={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()})
        G.save_npz_atomic(afile, x=x0, v=np.zeros_like(x0), c=np.array([0.0, 1.0], dtype=complex))
        C.write_json(sfile, st)
    atoms = st['atoms']
    m = G.masses_au(atoms)[:, None]
    new_points = 0
    stopped = False
    try:
        while st['n'] < a.nsteps:
            with np.load(afile) as z:
                arr = {k: np.array(z[k]) for k in z.files}
            n = st['n'] + 1
            if ctl.stopping or (a.stop_after_points is not None and new_points >= a.stop_after_points):
                stopped = True
                break
            rem = ctl.remaining()
            walls = [r.get('point_wall_s') or 0 for r in st['rows'][-3:]]
            if rem is not None and walls and rem < 0.5 * max(walls):
                C.log(f'remaining {rem:.0f}s < half a point: stopping for restart')
                ctl.sig = ctl.sig or 10
                stopped = True
                break
            if n == 0:
                x = arr['x']
            else:
                x = arr['x'] + arr['v'] * dt + 0.5 * arr['a'] * dt ** 2
            need = [qs]
            if a.nac_every and n % a.nac_every == 0:
                need.append('nac')
            el.fci_check = bool(a.fci_check_every and n % a.fci_check_every == 0)
            t0 = time.monotonic()
            stepdir = out / 'steps' / f't{n:04d}'
            res = el.point(stepdir, f'T{n:04d}', atoms, x, Path(st['prev_ref']) if st['prev_ref'] else None,
                           need, {q: w for q, w in st['warm'].items() if q in need})
            g = res['arrays'][qs]
            acc = -g / m
            v = arr['v'] if n == 0 else arr['v'] + 0.5 * (arr['a'] + acc) * dt
            ekin = float(0.5 * np.sum(m * v ** 2))
            e = res['e']
            row = dict(n=n, t_fs=n * a.dt_fs, step=stepdir.name, e_states=e.tolist(), e_pot=float(e[a.state]),
                       e_kin=ekin, e_tot=float(e[a.state]) + ekin, gap_eV=float((e[1] - e[0]) * 27.211386245988),
                       grad_max=float(np.max(np.abs(g))), residuals={q: d['residual'] for q, d in res['quantities'].items()},
                       iterations={q: d['iterations'] for q, d in res['quantities'].items()},
                       initial_residuals={q: d['initial_residual'] for q, d in res['quantities'].items()},
                       overlap_diag_abs=res.get('overlap_diag_abs'), root_signs=res.get('root_signs_applied'),
                       geometry=G.geometry_summary(atoms, x), fci_check=res.get('fci_check'))
            nac_t = None
            if 'nac' in res['arrays']:
                d01 = res['arrays']['nac']
                nac_t = float(np.sum(v * d01))
                row.update(nac_norm=float(np.linalg.norm(d01)), v_dot_nac=nac_t)
            # passive electronic amplitudes (needs T at both ends; reuse last known T otherwise)
            c = arr['c']
            if n > 0:
                prev = st['rows'][-1]
                t_a = prev.get('v_dot_nac', prev.get('v_dot_nac_used', 0.0)) or 0.0
                t_b = nac_t if nac_t is not None else t_a
                c, phop = propagate_amplitudes(c, prev['e_states'], e.tolist(), t_a, t_b, dt)
                row.update(p_hop_S1_to_S0=phop, pop_S0=float(abs(c[0]) ** 2), pop_S1=float(abs(c[1]) ** 2),
                           v_dot_nac_used=t_b)
            if n > 0:
                row['e_tot_drift_from_t0'] = row['e_tot'] - st['rows'][0]['e_tot']
                # overlap-based time-derivative coupling at t - dt/2 (Hammes-Schiffer & Tully 1994) from
                # the sign-aligned cross-geometry root overlaps O[i,j] = <psi_i(t-dt)|psi_j(t)>, compared
                # with the trapezoidal mean of the analytic v.d_01 at both ends
                O, sg = res.get('overlap_prev_new'), res.get('root_signs_applied')
                if O is not None and sg is not None:
                    Oa = np.array(O) * np.array(sg)[None, :]
                    row['tdc_overlap_01'] = float((Oa[0, 1] - Oa[1, 0]) / (2.0 * dt))
                    prev = st['rows'][-1]
                    if prev.get('v_dot_nac') is not None and nac_t is not None:
                        row['tdc_analytic_mid_01'] = 0.5 * (prev['v_dot_nac'] + nac_t)
            row['point_wall_s'] = time.monotonic() - t0
            st['rows'].append(row)
            st['prev_ref'] = res['ref']
            st['warm'] = {q: w for q, w in E.Elec.warm_out(res).items() if w}
            st['n'] = n
            G.save_npz_atomic(afile, x=x, v=v, a=acc, c=c)
            C.write_json(sfile, st)
            new_points += 1
            done = [out / 'steps' / r['step'] for r in st['rows'][:-2]]
            E.prune_checkpoints(done, list(st['warm'].values()))
            with open(out / 'trajectory.xyz', 'a') as f:
                f.write(G.xyz_block(atoms, x, f't={n * a.dt_fs:.2f} fs E1={e[a.state]:.10f} Etot={row["e_tot"]:.10f}'))
            C.log(f't={n * a.dt_fs:5.2f} fs E0={e[0]:.8f} E1={e[1]:.8f} T={ekin:.3e} Etot={row["e_tot"]:.10f} '
                  f'drift={row.get("e_tot_drift_from_t0", 0):.2e} gap={row["gap_eV"]:.3f} eV '
                  f'|d|={row.get("nac_norm")} r={row["residuals"]} wall={row["point_wall_s"]:.0f}s')
        else:
            st['complete'] = True
            et = np.array([r['e_tot'] for r in st['rows']])
            st['summary'] = dict(steps=len(st['rows']) - 1, t_fs=st['rows'][-1]['t_fs'],
                                 e_tot_max_dev=float(np.max(np.abs(et - et[0]))),
                                 e_tot_drift=float(et[-1] - et[0]),
                                 gap_eV_range=[min(r['gap_eV'] for r in st['rows']), max(r['gap_eV'] for r in st['rows'])],
                                 max_nac_norm=max((r.get('nac_norm') or 0) for r in st['rows']),
                                 final_pop_S0=st['rows'][-1].get('pop_S0'))
            C.write_json(sfile, st)
            C.log('trajectory complete', st['summary'])
    except E.Incomplete as exc:
        C.log('incomplete:', exc)
        stopped = True
    except Exception as exc:  # noqa: BLE001
        C.log('FAILED', repr(exc))
        traceback.print_exc()
        (out / 'FAILED').write_text(traceback.format_exc())
        return 1
    rem = ctl.remaining()
    if stopped and (ctl.sig == 10 or (rem is not None and rem < 3600)):
        C.log('Restart with the same output directory to continue.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
