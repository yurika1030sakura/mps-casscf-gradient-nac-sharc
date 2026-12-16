"""One electronic-structure point for the application drivers.

point(stepdir, ...) =
  1. refpoint.py child: SA-DMRG-CASSCF reference at the new geometry, warm
     started from the previous point (orbitals + multi-root MPS), state
     continuity overlaps and root-sign alignment;
  2. prod_driver.py children (the production response driver, unchanged):
     one per requested quantity (g0, g1 = state gradients, nac = S0/S1 NAC),
     warm-started from the previous point's converged response (or from this
     point's own last checkpoint after an interruption), run concurrently with
     the cores split between them or sequentially;
  3. optional fci_check.py child (C4/C8 only).

Everything is restartable from disk: a finished reference has ref/DONE, a
finished quantity has an attempt directory whose result.json is complete and
accepted, a finished point has POINT_DONE + point_result.json.  An attempt
stopped by the wall-limit signal leaves its checkpoints; the next run warm
starts from them at the same geometry.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

import geo_common as G

C = G.C
# stop reasons of a solve that really ended (as opposed to wall limit / signal / scratch reserve / kill)
REAL_STOPS = ('max_iter', 'solver_error', 'solver_returned', 'converged', 'derivative_converged',
              'iteration_budget')
QUANT = {'g0': ('gradient', 0, None), 'g1': ('gradient', 1, None), 'nac': ('nac', None, (0, 1))}


class Incomplete(Exception):
    """Stopped by signal / wall limit; resume later from disk."""


class ElecError(Exception):
    pass


class Elec:
    def __init__(self, ctl, *, nroots=2, state_m=256, mz=1024, tol=1e-5, accept_tol=1e-4, hard_tol=1e-3,
                 max_iter=6, check_every=1, max_attempts=3, threads=32, parallel=True, stack_ref=12000,
                 stack_resp=16000, min_scratch_ref=5.0, min_scratch_resp=15.0, scratch_reserve=4.0,
                 seed=20260909, orbital_tol=1e-6, sweep_tol=1e-10, fci_check=False, guess_ref=None,
                 assembly_estimate_s=300.0, warm_max_disp=0.1, deriv_tol=None):
        self.ctl = ctl
        # deriv_tol (12-11): also stop a response when its assembled derivative changes by < deriv_tol between
        # iterates (prod_driver --assemble-every --deriv-tol).  At M_z = 2M the true residual stalls at a compression
        # floor (C16 S1/NAC 2-3e-4, C20 >= 3e-4) while the derivative is already converged (C16 S1 3e-8 Eh/a0 from
        # the tight value after 2 iterations); such a stop is accepted if rho <= hard_tol.
        self.deriv_tol = deriv_tol
        self.__dict__.update(dict(nroots=nroots, state_m=state_m, mz=mz, tol=tol, accept_tol=accept_tol,
                                  hard_tol=hard_tol, max_iter=max_iter, check_every=check_every,
                                  max_attempts=max_attempts, threads=threads, parallel=parallel,
                                  stack_ref=stack_ref, stack_resp=stack_resp, min_scratch_ref=min_scratch_ref,
                                  min_scratch_resp=min_scratch_resp, scratch_reserve=scratch_reserve, seed=seed,
                                  orbital_tol=orbital_tol, sweep_tol=sweep_tol, fci_check=fci_check,
                                  guess_ref=None if guess_ref is None else Path(guess_ref),
                                  assembly_estimate_s=assembly_estimate_s, warm_max_disp=warm_max_disp))

    # ------------------------------------------------------------------ ref
    def _reference(self, stepdir, tag, prev_ref):
        ref = stepdir / 'ref'
        if (ref / 'DONE').exists():
            return ref
        for attempt in range(2):
            if ref.exists():
                shutil.move(str(ref), str(stepdir / f'ref_failed_{int(time.time())}'))
            cmd = [G.PY, G.TOOLS / 'refpoint.py', '--geom', stepdir / 'geom.npz', '--out', ref,
                   '--nroots', self.nroots, '--state-m', self.state_m, '--seed', self.seed + attempt,
                   '--orbital-tol', self.orbital_tol, '--sweep-tol', self.sweep_tol, '--threads', self.threads,
                   '--stack-mb', self.stack_ref, '--min-scratch-gib', self.min_scratch_ref, '--tag', tag]
            if prev_ref is not None:
                cmd += ['--prev', prev_ref]
            else:
                cmd += ['--guess', self.guess_ref]
            ref.mkdir(parents=True, exist_ok=True)
            code, = self.ctl.run([cmd], [G.child_env(self.threads)], [stepdir / 'ref.log'], ['ref'])
            if (ref / 'DONE').exists():
                return ref
            if self.ctl.stopping:
                raise Incomplete('signal during reference build')
            C.log(f'reference build failed at {stepdir} (code {code}); attempt {attempt + 1}/2')
        raise ElecError(f'reference build failed twice at {stepdir}; see {stepdir}/ref.log')

    # ------------------------------------------------------------ responses
    @staticmethod
    def _attempts(qdir):
        return sorted(p for p in qdir.glob('a[0-9][0-9]') if p.is_dir())

    @staticmethod
    def _latest_checkpoint(adir):
        cks = sorted((adir / 'checkpoints').glob('iter_*')) if (adir / 'checkpoints').exists() else []
        cks = [c for c in cks if (c / 'finalresp.npz').exists() and (c / 'response_mps.tar.gz').exists()]
        return cks[-1] if cks else None

    def _status(self, adir):
        r = G.load_json(adir / 'result.json', {})
        res = r.get('final_true_residual_relative')
        ok = bool(r.get('complete')) and (adir / 'derivative.npz').exists()
        return dict(result=r, residual=res, has_derivative=ok, stop=r.get('stop_reason'),
                    accepted=ok and G.finite(res) and (res <= self.accept_tol or (
                        r.get('stop_reason') == 'derivative_converged' and res <= self.hard_tol)),
                    warm=r.get('warm_start'))

    def _command(self, stepdir, q, adir, warm, threads):
        kind, state, pair = QUANT[q]
        cmd = [G.PY, G.TOOLS / 'prod_driver.py', '--reference', stepdir / 'ref', '--quantity', kind,
               '--mz', self.mz, '--tol', self.tol, '--max-iter', self.max_iter, '--check-every', self.check_every,
               '--keep-checkpoints', 'last', '--stack-mb', self.stack_resp, '--threads', threads,
               '--min-scratch-gib', self.min_scratch_resp, '--scratch-reserve-gib', self.scratch_reserve,
               '--assembly-estimate-s', self.assembly_estimate_s, '--out', adir]
        cmd += ['--state', state] if kind == 'gradient' else ['--pair', *pair]
        if self.deriv_tol:
            cmd += ['--assemble-every', '--deriv-tol', self.deriv_tol]
        rem = self.ctl.remaining()
        if rem is not None:
            cmd += ['--walltime-s', int(max(rem, 60))]
        if warm is not None:
            cmd += ['--warm-start', warm]
        return cmd

    def _responses(self, stepdir, need, warm_in):
        final = {}
        for _round in range(self.max_attempts + 2):
            todo = []
            for q in need:
                if q in final:
                    continue
                qdir = stepdir / q
                qdir.mkdir(exist_ok=True)
                atts = self._attempts(qdir)
                if atts:
                    st = self._status(atts[-1])
                    if st['accepted']:
                        final[q] = (atts[-1], st)
                        continue
                    real = [x for x in atts if self._status(x)['stop'] in REAL_STOPS]
                    if len(real) >= self.max_attempts:
                        if st['has_derivative'] and G.finite(st['residual']) and st['residual'] <= self.hard_tol:
                            C.log(f'{stepdir.name}/{q}: accepting r={st["residual"]:.2e} > accept_tol after '
                                  f'{len(atts)} attempts')
                            final[q] = (atts[-1], dict(st, accepted_loose=True))
                            continue
                        raise ElecError(f'{stepdir}/{q}: not converged after {len(atts)} attempts '
                                        f'(r={st["residual"]}, stop={st["stop"]})')
                # warm start: own last checkpoint (same geometry) > previous point's response
                warm = None
                for a in reversed(atts):
                    warm = self._latest_checkpoint(a)
                    if warm is not None:
                        break
                    w = G.load_json(a / 'result.json', {}).get('warm_start')
                    if w and Path(w).exists():
                        warm = Path(w)
                        break
                if warm is None and warm_in.get(q) is not None and Path(warm_in[q]).exists():
                    warm = Path(warm_in[q])
                adir = qdir / f'a{len(atts):02d}'
                todo.append((q, adir, warm))
            if not todo:
                break
            if self.ctl.stopping:
                raise Incomplete('signal before response solves')
            n = len(todo) if self.parallel else 1
            per = max(1, self.threads // n)
            groups = [todo] if self.parallel else [[t] for t in todo]
            for grp in groups:
                cmds = [self._command(stepdir, q, adir, warm, per if self.parallel else self.threads)
                        for q, adir, warm in grp]
                for q, adir, warm in grp:
                    adir.mkdir(parents=True, exist_ok=True)
                self.ctl.run(cmds, [G.child_env(per if self.parallel else self.threads)] * len(grp),
                             [stepdir / f'{q}.log' for q, _, _ in grp], ['prod'] * len(grp))
                if self.ctl.stopping:
                    raise Incomplete('signal during response solves')
            for q, adir, warm in todo:
                st = self._status(adir)
                if st['stop'] in ('walltime',) or (st['stop'] or '').startswith('signal'):
                    raise Incomplete(f'{q} stopped by {st["stop"]}')
        missing = [q for q in need if q not in final]
        if missing:
            raise ElecError(f'{stepdir}: unresolved quantities {missing}')
        return final

    # ---------------------------------------------------------------- point
    def point(self, stepdir, tag, atoms, coords, prev_ref, need, warm_in=None):
        stepdir = Path(stepdir)
        stepdir.mkdir(parents=True, exist_ok=True)
        if (stepdir / 'POINT_DONE').exists():
            return self.load(stepdir)
        gfile = stepdir / 'geom.npz'
        if gfile.exists():
            with np.load(gfile) as z:
                if np.max(np.abs(np.array(z['coords_bohr']) - coords)) > 1e-10:
                    raise ElecError(f'{stepdir}: stored geometry differs from the requested one')
        else:
            G.save_npz_atomic(gfile, atoms=np.array(atoms), coords_bohr=coords)
        t0 = time.monotonic()
        # cross-geometry response warm start only for small displacements
        # (C4 test: a 0.16 Bohr random distortion still leaves r0 ~ 0.1, so a
        # large optimisation step gains nothing and pays one extra matvec)
        disp = None
        if prev_ref is not None:
            with np.load(Path(prev_ref) / 'reference.npz', allow_pickle=False) as z:
                disp = float(np.linalg.norm(np.array(z['coords_bohr']) - coords))
        warm_in = dict(warm_in or {})
        if disp is None or disp > self.warm_max_disp:
            warm_in = {}
        ref = self._reference(stepdir, tag, prev_ref)
        pinfo = G.load_json(ref / 'point.json')
        final = self._responses(stepdir, need, warm_in)
        res = dict(step=stepdir.name, tag=tag, ref=str(ref), e_states=pinfo['e_states'],
                   displacement_from_prev_bohr=disp, cross_geometry_warm_start=bool(warm_in),
                   overlap_prev_new=pinfo.get('overlap_prev_new'), overlap_diag_abs=pinfo.get('overlap_diag_abs'),
                   root_signs_applied=pinfo.get('root_signs_applied'),
                   root_character_swap=pinfo.get('root_character_swap'),
                   active_sigma_min_vs_seed=pinfo.get('active_sigma_min_vs_seed'),
                   ref_build_wall_s=pinfo.get('build_wall_s'), dmrg_warm_start=pinfo.get('dmrg_warm_start'),
                   quantities={})
        for q, (adir, st) in final.items():
            r = st['result']
            ck = self._latest_checkpoint(adir)
            res['quantities'][q] = dict(
                attempt=str(adir), derivative=str(adir / 'derivative.npz'), residual=st['residual'],
                accepted_loose=bool(st.get('accepted_loose')), stop=st['stop'], iterations=r.get('iterations'),
                warm_start=r.get('warm_start'),
                initial_residual=(r.get('initial_certificate') or {}).get('true_residual_relative'),
                solve_wall_s=r.get('solve_wall_s'), total_wall_s=r.get('total_wall_s'),
                peak_rss_gib=r.get('peak_rss_gib'),
                next_warm=str(ck) if ck is not None else r.get('warm_start'))
        if self.fci_check:
            out = stepdir / 'fci_check.json'
            if not out.exists():
                cmd = [G.PY, G.TOOLS / 'fci_check.py', '--ref', ref, '--out', out]
                for q in final:
                    cmd += [f'--{q}', res['quantities'][q]['derivative']]
                self.ctl.run([cmd], [G.child_env(1)], [stepdir / 'fci_check.log'], ['fci'])
            res['fci_check'] = G.load_json(out)
        res['point_wall_s_this_run'] = time.monotonic() - t0
        C.write_json(stepdir / 'point_result.json', res)
        (stepdir / 'POINT_DONE').write_text(time.strftime('%Y-%m-%dT%H:%M:%S') + '\n')
        return self.load(stepdir)

    @staticmethod
    def load(stepdir):
        res = json.loads((Path(stepdir) / 'point_result.json').read_text())
        arrays = {}
        for q, d in res['quantities'].items():
            with np.load(d['derivative'], allow_pickle=False) as z:
                arrays[q] = np.array(z['value'], dtype=float)
        res['arrays'] = arrays
        res['e'] = np.array(res['e_states'], dtype=float)
        return res

    @staticmethod
    def warm_out(res):
        return {q: d.get('next_warm') for q, d in res['quantities'].items()}


def prune_checkpoints(stepdirs, keep_paths):
    """Delete response checkpoints of finished steps unless referenced."""
    keep = {str(Path(p)) for p in keep_paths if p}
    for sd in stepdirs:
        for ck in Path(sd).glob('*/a[0-9][0-9]/checkpoints/iter_*'):
            if str(ck) not in keep:
                shutil.rmtree(ck, ignore_errors=True)
