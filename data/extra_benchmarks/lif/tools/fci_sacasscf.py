#!/usr/bin/env python
"""Exact-CI (FCI) SA-CASSCF reference and analytic derivatives, started from a
converged DMRG-SCF reference's orbitals (same geometry, basis, CAS, weights).

Stages (each saved as soon as it finishes; a rerun skips finished stages):
  casscf  : direct_spin0 FCI SA-CASSCF from the DMRG orbitals.  A CASCI at the DMRG
            orbitals is solved first; if any of its roots is not a singlet the
            CASSCF uses PySCF's spin penalty (fix_spin_, ss=0), otherwise plain
            direct_spin0 (symmetric C: no triplets).  Checkpoint (mo + CI) every
            --ckpt-interval-s seconds and at the end.  Final checks: orbital
            gradient, CI eigen-residuals, <S^2> (RDM based), energies vs DMRG.
  grad_s0 : pyscf.grad.sacasscf Lagrange gradient of state 0
  nac_01  : pyscf.nac.sacasscf NAC, state=(0,1) -> <1|d0/dR>, use_etfs=False
            (CSF term INCLUDED), mult_ediff=False; the CSF term is also saved.
  grad_s1 : gradient of state 1
Lagrange (CG) restart: the current multiplier vector is written every
--ckpt-interval-s seconds and used as the CG initial guess on a rerun.
PySCF's default CG callback applies the Hessian once more per iteration only to
log |geff|; it is replaced by a callback that does not (same iterates).

Timing/memory: per stage wall, CPU, effective cores, peak RSS (sampled every 2 s),
and counts/times of the FCI kernels (sigma builds, RDMs).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import common as C  # noqa: E402


class StallStop(Exception):
    pass


class RSSSampler(threading.Thread):
    def __init__(self, period=2.0):
        super().__init__(daemon=True)
        self.period = period
        self.stage_max = 0.0
        self.global_max = 0.0
        self._stop = threading.Event()

    def run(self):
        while not self._stop.is_set():
            r = C.current_rss_gib() or 0.0
            self.stage_max = max(self.stage_max, r)
            self.global_max = max(self.global_max, r)
            self._stop.wait(self.period)

    def reset(self):
        r = C.current_rss_gib() or 0.0
        self.stage_max = r

    def stop(self):
        self._stop.set()


KERNEL_STATS = {}
FLAGS = dict(signal=None)


def _on_signal(signum, frame):
    # cannot interrupt PySCF's C kernels; force a checkpoint at the next callback
    FLAGS['signal'] = int(signum)
    print(time.strftime('[%Y-%m-%d %H:%M:%S]'), f'signal {signum}: checkpoint at next callback', flush=True)


def instrument_fci_kernels():
    """Count/time FCI kernels at the base-class level (no nested double counts)."""
    from pyscf.fci import direct_spin0, direct_spin1
    import types
    classes = [direct_spin0.FCISolver, direct_spin1.FCISolver] + \
        ([direct_spin1.FCIBase] if hasattr(direct_spin1, 'FCIBase') else [])
    for cls in classes:
        for name in ('contract_2e', 'make_rdm12', 'make_rdm12s', 'trans_rdm12', 'contract_1e'):
            if name not in cls.__dict__:
                continue
            orig = cls.__dict__[name]
            if not isinstance(orig, types.FunctionType) or getattr(orig, '_jpca_wrapped', False):
                continue  # only plain methods (staticmethods keep their own signature)
            key = f'{cls.__module__.split(".")[-1]}.{name}'

            def make(orig=orig, key=key):
                def wrapper(*a, **k):
                    t, c = time.monotonic(), C._cpu_s()
                    try:
                        return orig(*a, **k)
                    finally:
                        row = KERNEL_STATS.setdefault(key, dict(calls=0, wall_s=0.0, cpu_s=0.0))
                        row['calls'] += 1
                        row['wall_s'] += time.monotonic() - t
                        row['cpu_s'] += C._cpu_s() - c
                wrapper._jpca_wrapped = True
                return wrapper
            setattr(cls, name, make())


def kernel_snapshot():
    return {k: dict(v) for k, v in KERNEL_STATS.items()}


def kernel_delta(before):
    out = {}
    for k, v in KERNEL_STATS.items():
        b = before.get(k, dict(calls=0, wall_s=0.0, cpu_s=0.0))
        d = dict(calls=v['calls'] - b['calls'], wall_s=v['wall_s'] - b['wall_s'], cpu_s=v['cpu_s'] - b['cpu_s'])
        if d['calls']:
            d['wall_per_call_s'] = d['wall_s'] / d['calls']
            out[k] = d
    return out


def atomic_savez(path, **arrays):
    path = Path(path)
    tmp = path.with_name(path.stem + '.tmp.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def atomic_save_npy(path, arr):
    path = Path(path)
    tmp = path.with_name(path.stem + '.tmp.npy')
    np.save(tmp, arr)
    os.replace(tmp, path)


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--reference', required=True, type=Path, help='DMRG reference dir (reference.npz + result.json)')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--threads', type=int, default=None)
    p.add_argument('--max-memory-mb', type=float, default=None,
                   help='PySCF max_memory (default: 85%% of SLURM_MEM_PER_NODE or 4000)')
    p.add_argument('--conv-tol-grad', type=float, default=1e-7, help='SA-CASSCF orbital-gradient threshold')
    p.add_argument('--conv-tol', type=float, default=1e-12, help='SA-CASSCF energy threshold')
    p.add_argument('--ci-conv-tol', type=float, default=1e-12)
    p.add_argument('--ci-residual', type=float, default=1e-8)
    p.add_argument('--lag-rtol', type=float, default=1e-8, help='Lagrange CG relative tolerance')
    p.add_argument('--lag-atol', type=float, default=1e-12)
    p.add_argument('--lag-max-cycle', type=int, default=300)
    p.add_argument('--quantities', nargs='+', default=['grad_s0', 'nac_01', 'grad_s1'],
                   choices=['grad_s0', 'nac_01', 'grad_s1'])
    p.add_argument('--spin-check', choices=['auto', 'penalty', 'none'], default='auto')
    p.add_argument('--ckpt-interval-s', type=float, default=1800.0)
    p.add_argument('--keep-ci', action='store_true', help='keep casscf.npz CI vectors after all stages (default: keep)')
    p.add_argument('--drop-ci-at-end', action='store_true', help='delete the CI vectors once every stage is done')
    p.add_argument('--verbose', type=int, default=4)
    return p.parse_args()


def main():
    a = parse()
    a.out.mkdir(parents=True, exist_ok=True)
    rfile = a.out / 'result.json'
    R = json.loads(rfile.read_text()) if rfile.exists() else {}
    R.setdefault('attempts', [])
    attempt = dict(start=time.strftime('%Y-%m-%dT%H:%M:%S'), argv=sys.argv)
    R['attempts'].append(attempt)
    R.update(tool='fci_sacasscf.py', reference=str(a.reference), complete=False)
    R.setdefault('stages', {})
    import signal
    signal.signal(signal.SIGUSR1, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    sampler = RSSSampler()
    sampler.start()
    meter = C.Meter()

    def save():
        R['meter_this_attempt'] = meter.snap(since_last=False)
        R['kernel_stats_this_attempt'] = kernel_snapshot()
        C.write_json(rfile, R)

    try:
        from pyscf import gto, scf, mcscf, fci, lib
        threads = C.thread_count(a.threads)
        lib.num_threads(threads)
        mem_mb = a.max_memory_mb
        if mem_mb is None:
            slurm = os.environ.get('SLURM_MEM_PER_NODE')
            mem_mb = 0.85 * float(slurm) if slurm else 4000.0
        attempt.update(threads=threads, max_memory_mb=mem_mb, runtime=C.runtime_identity())
        instrument_fci_kernels()
        src = json.loads((a.reference / 'result.json').read_text())
        model = src.get('system', {'basis': 'sto-3g', 'charge': 0, 'spin': 0})
        with np.load(a.reference / 'reference.npz', allow_pickle=False) as z:
            atoms = z['atoms'].tolist()
            coords = np.array(z['coords_bohr'])
            mo_dmrg = np.array(z['mo'])
            e_dmrg = np.array(z['e_states'], dtype=float)
            ncas = int(z['ncas'])
            nelec = tuple(int(x) for x in z['nelecas'])
            ncore_ref = int(z['ncore'])
        nr = len(e_dmrg)
        weights = [1.0 / nr] * nr
        R.update(system=model, ncas=ncas, nelecas=list(nelec), nroots=nr, weights=weights,
                 reference_sha256={n: C.sha256(a.reference / n) for n in ['reference.npz', 'result.json']},
                 dmrg_e_states=e_dmrg.tolist(), dmrg_state_m=src.get('arguments', {}).get('state_m'),
                 dmrg_orbital_gradient_norm=src.get('build', {}).get('orbital_gradient_norm'))
        from math import comb
        R['n_determinants'] = comb(ncas, nelec[0]) * comb(ncas, nelec[1])
        R['ci_vector_gib'] = R['n_determinants'] * 8 / C.GIB
        logname = a.out / f"pyscf_{time.strftime('%Y%m%d_%H%M%S')}.log"
        mol = gto.M(atom=list(zip(atoms, coords)), unit='Bohr', basis=model['basis'], charge=model.get('charge', 0),
                    spin=model.get('spin', 0), verbose=a.verbose, output=str(logname), max_memory=mem_mb)
        R['nao'] = int(mol.nao)
        save()
        t = time.monotonic()
        mf = scf.RHF(mol)
        mf.conv_tol = 1e-12
        mf.max_memory = mem_mb
        mf.kernel()
        if not mf.converged:
            raise RuntimeError('RHF setup failed')
        R['rhf_wall_s'] = time.monotonic() - t
        S = mol.intor('int1e_ovlp')
        orth = float(np.max(np.abs(mo_dmrg.T @ S @ mo_dmrg - np.eye(mo_dmrg.shape[1]))))
        if orth > 1e-8:
            raise RuntimeError(f'DMRG orbitals do not match geometry/basis (orthonormality error {orth:.2e})')

        def new_mc(penalty):
            mc = mcscf.CASSCF(mf, ncas, nelec)
            if mc.ncore != ncore_ref:
                raise RuntimeError('core/active partition mismatch')
            mc.fcisolver = fci.direct_spin0.FCI(mol)
            if penalty:
                mc.fix_spin_(ss=0, shift=0.5)
            mc.fcisolver.conv_tol = a.ci_conv_tol
            mc.fcisolver.conv_tol_residual = a.ci_residual
            mc.fcisolver.max_cycle = 300
            mc.fcisolver.max_memory = mem_mb
            mc.fcisolver.lindep = 1e-14
            mc = mc.state_average_(weights)
            mc.conv_tol = a.conv_tol
            mc.conv_tol_grad = a.conv_tol_grad
            mc.max_cycle_macro = 40
            mc.max_memory = mem_mb
            # tiny-gradient regime (start is the DMRG-SCF stationary point): the
            # augmented-Hessian thresholds must resolve rotations of ~1e-8, as in
            # the C4/C8 exact references (run_pi_exact_reference.py)
            mc.ah_start_tol = 1e-10
            mc.ah_start_cycle = 8
            mc.ah_lindep = 1e-24
            mc.ah_conv_tol = 1e-20
            mc.fcisolver.max_memory = mem_mb
            return mc

        # ------------------------------------------------------------------ casscf
        cfile = a.out / 'casscf.npz'
        st = R['stages'].get('casscf', {})
        if st.get('complete') and cfile.exists():
            with np.load(cfile, allow_pickle=False) as z:
                mo = np.array(z['mo'])
                e_fci = np.array(z['e_states'])
                ci = [np.array(z[f'ci_{i}']) for i in range(nr)]
            penalty = bool(st.get('spin_penalty'))
            mc = new_mc(penalty)
            mc.mo_coeff = mo
            mc.ci = ci
            mc.fcisolver.e_states = list(e_fci)
            mc.e_tot = float(np.dot(weights, e_fci))
            mc.converged = True
            C.log('casscf: loaded finished stage from', cfile)
        else:
            sampler.reset()
            t0, c0, k0 = time.monotonic(), C._cpu_s(), kernel_snapshot()
            st = dict(R['stages'].get('casscf', {}), complete=False)
            R['stages']['casscf'] = st
            ck = a.out / 'casscf_ckpt.npz'
            ci0 = None
            mo_start = mo_dmrg
            penalty = a.spin_check == 'penalty'
            if ck.exists():
                with np.load(ck, allow_pickle=False) as z:
                    mo_start = np.array(z['mo'])
                    ci0 = [np.array(z[f'ci_{i}']) for i in range(nr)]
                    penalty = bool(z['spin_penalty'])
                st['restarted_from_checkpoint'] = str(ck)
                C.log('casscf: restarting from checkpoint', ck)
            elif a.spin_check != 'none':
                # CASCI at the DMRG orbitals: state identity and spin of the exact roots
                tc = time.monotonic()
                mci = mcscf.CASCI(mf, ncas, nelec)
                mci.fcisolver = fci.direct_spin0.FCI(mol)
                mci.fcisolver.nroots = nr
                mci.fcisolver.conv_tol = a.ci_conv_tol
                mci.fcisolver.conv_tol_residual = a.ci_residual
                mci.fcisolver.max_cycle = 300
                mci.fcisolver.max_memory = mem_mb
                mci.max_memory = mem_mb
                e_ci, _, ci_ci = mci.kernel(mo_dmrg)[:3]
                e_ci = np.atleast_1d(e_ci)
                ss = []
                for c in ci_ci:
                    ss.append(float(fci.spin_op.spin_square(c, ncas, nelec)[0]))
                st['casci_at_dmrg_orbitals'] = dict(e_states=e_ci.tolist(), s2=ss,
                                                    e_minus_dmrg=(e_ci - e_dmrg).tolist(),
                                                    wall_s=time.monotonic() - tc)
                C.log('CASCI at DMRG orbitals:', st['casci_at_dmrg_orbitals'])
                if a.spin_check == 'auto' and max(abs(x) for x in ss) > 1e-6:
                    penalty = True
                else:
                    ci0 = [np.asarray(c) for c in ci_ci]  # no copies (C16: 1.3 GB each)
                del mci, ci_ci
                save()
            st['spin_penalty'] = penalty
            mc = new_mc(penalty)
            last = dict(t=time.monotonic())

            hist = []

            def callback(envs):
                st['macro_iterations'] = int(envs.get('imacro', 0)) + 1
                st['last_norm_gorb'] = float(envs.get('norm_gorb', np.nan))
                st['last_e_tot'] = float(envs.get('e_tot', np.nan))
                hist.append(st['last_norm_gorb'])
                stash.update(mo=envs.get('mo'), fcivec=envs.get('fcivec'))
                if time.monotonic() - last['t'] > a.ckpt_interval_s or (FLAGS['signal'] and not FLAGS.get('saved')):
                    FLAGS['saved'] = bool(FLAGS['signal'])
                    civ = envs.get('fcivec')
                    try:
                        atomic_savez(ck, mo=envs['mo'], spin_penalty=np.array(penalty),
                                     **{f'ci_{i}': np.asarray(c) for i, c in enumerate(civ)})
                        st['checkpoint_written'] = time.strftime('%Y-%m-%dT%H:%M:%S')
                    except Exception as exc:  # checkpointing must never kill the run
                        st['checkpoint_error'] = repr(exc)
                    last['t'] = time.monotonic()
                save()
                # stall guard: no progress over 4 macro iterations while already
                # within 20x of the threshold -> stop (each macro iteration costs a
                # CASCI re-solve; PySCF would otherwise spin to max_cycle_macro)
                if (len(hist) >= 5 and hist[-1] < 20 * a.conv_tol_grad
                        and min(hist[-4:]) > 0.9 * hist[-5]):
                    raise StallStop()
            stash = {}
            mc.callback = callback
            try:
                mc.kernel(mo_start, ci0=ci0)
            except StallStop:
                st['stalled_stop'] = dict(norm_gorb_history=hist)
                C.log('casscf: orbital gradient stalled at', hist[-1], '-> final CASCI with the last orbitals')
                mc.mo_coeff = stash['mo']
                mc.casci(stash['mo'], ci0=stash['fcivec'])
                mc.converged = False
            mo = mc.mo_coeff
            ci = [np.asarray(c) for c in mc.ci]
            e_fci = np.asarray(mc.e_states, dtype=float)
            st['optimisation_wall_s'] = time.monotonic() - t0
            # ---- checks
            tch = time.monotonic()
            rdm1, rdm2 = mc.fcisolver.make_rdm12(mc.ci, ncas, nelec)
            gnorm = float(np.linalg.norm(mc.get_grad(mo, casdm1_casdm2=(rdm1, rdm2))))
            h1, ecore = mc.get_h1eff(mo)
            h2 = mc.get_h2eff(mo)
            heff = fci.direct_spin1.absorb_h1e(h1, h2, ncas, nelec, 0.5)
            resid, spins = [], []
            for e, c in zip(e_fci, ci):
                hc = fci.direct_spin1.contract_2e(heff, c, ncas, nelec)  # independent general kernel
                resid.append(float(np.linalg.norm(hc - (e - ecore) * c)))
                del hc
                spins.append(float(fci.spin_op.spin_square(c, ncas, nelec)[0]))
            gram = np.array([[float(np.dot(x.ravel(), y.ravel())) for y in ci] for x in ci])
            from scipy.optimize import linear_sum_assignment
            rows, cols = linear_sum_assignment(np.abs(e_dmrg[:, None] - e_fci[None, :]))
            st.update(converged=bool(mc.converged), orbital_gradient_norm=gnorm, ci_eigen_residuals=resid,
                      s2=spins, root_gram_error=float(np.max(np.abs(gram - np.eye(nr)))),
                      e_states=e_fci.tolist(), e_dmrg_minus_fci=(e_dmrg - e_fci).tolist(),
                      dmrg_to_fci_assignment=cols.tolist(), checks_wall_s=time.monotonic() - tch)
            atomic_savez(cfile, mo=mo, e_states=e_fci, coords_bohr=coords, spin_penalty=np.array(penalty),
                         **{f'ci_{i}': c for i, c in enumerate(ci)})
            if ck.exists():
                ck.unlink()
            st.update(complete=True, wall_s=time.monotonic() - t0, cpu_s=C._cpu_s() - c0,
                      peak_rss_gib=sampler.stage_max, kernels=kernel_delta(k0))
            st['effective_cores'] = st['cpu_s'] / max(st['wall_s'], 1e-9)
            st['qualified'] = bool(mc.converged and gnorm <= 10 * a.conv_tol_grad and max(resid) < 1e-6
                                   and max(abs(x) for x in spins) < 1e-6 and list(cols) == list(range(nr)))
            C.log('casscf done:', {k: st[k] for k in ['converged', 'orbital_gradient_norm', 's2', 'e_dmrg_minus_fci', 'wall_s']})
            save()
            mc.converged = True
        R['fci_e_states'] = list(map(float, mc.e_states))

        # --------------------------------------------------------------- derivatives
        from pyscf.nac.sacasscf import NonAdiabaticCouplings
        for q in a.quantities:
            outnpz = a.out / f'{q}.npz'
            st = R['stages'].get(q, {})
            if st.get('complete') and outnpz.exists():
                C.log(q, 'already done')
                continue
            st = dict(complete=False)
            R['stages'][q] = st
            sampler.reset()
            t0, c0, k0 = time.monotonic(), C._cpu_s(), kernel_snapshot()
            if q == 'nac_01':
                obj = NonAdiabaticCouplings(mc)
                obj.use_etfs = False
                obj.mult_ediff = False
            else:
                obj = mc.nuc_grad_method()
            obj.conv_rtol = a.lag_rtol
            obj.conv_atol = a.lag_atol
            obj.max_cycle = a.lag_max_cycle
            lfile = a.out / f'{q}_lvec.npy'
            itlog = []
            lastsave = dict(t=time.monotonic())

            def get_init_guess(bvec, Adiag, Aop, precond, lfile=lfile, st=st):
                if lfile.exists():
                    x = np.load(lfile)
                    if x.shape == bvec.shape and np.isfinite(x).all():
                        st['cg_restarted_from'] = str(lfile)
                        C.log('CG initial guess from saved multipliers', lfile)
                        return x
                return precond(-bvec)

            def get_lagrange_callback(Lvec_last, itvec, geff_op, lfile=lfile, st=st, itlog=itlog):
                tstart = time.monotonic()

                def cb(x):
                    itvec[0] += 1
                    dx = float(np.linalg.norm(x - Lvec_last))
                    Lvec_last[:] = x[:]
                    row = dict(it=int(itvec[0]), dLvec=dx, Lvec=float(np.linalg.norm(x)),
                               wall_s=time.monotonic() - tstart, rss_gib=C.current_rss_gib())
                    itlog.append(row)
                    C.log(f'{q} CG it {row["it"]} |dL|={dx:.3e} |L|={row["Lvec"]:.6e} t={row["wall_s"]:.0f}s rss={row["rss_gib"]:.1f}G')
                    st['cg_iterations_log'] = itlog[-400:]
                    if time.monotonic() - lastsave['t'] > a.ckpt_interval_s or (FLAGS['signal'] and not FLAGS.get('saved')):
                        FLAGS['saved'] = bool(FLAGS['signal'])
                        try:
                            atomic_save_npy(lfile, x)
                            st['cg_checkpoint_it'] = row['it']
                        except Exception as exc:
                            st['cg_checkpoint_error'] = repr(exc)
                        lastsave['t'] = time.monotonic()
                    save()
                return cb
            obj.get_init_guess = get_init_guess
            obj.get_lagrange_callback = get_lagrange_callback
            # debug_lagrange (run at verbose>=INFO) only logs, but computes 3 x nroots
            # RDM-based <S^2> of CI-sized vectors -- skip it (no effect on results)
            obj.debug_lagrange = lambda *args, **kwargs: None
            if q == 'nac_01':
                value = obj.kernel(state=(0, 1), use_etfs=False, mult_ediff=False)
                de = float(mc.e_states[1] - mc.e_states[0])
                csf = obj.nac_csf(state=(0, 1)) / de
                extra = dict(nac_csf=np.asarray(csf), nac_without_csf=np.asarray(value) - np.asarray(csf))
                st.update(definition='<1|d0/dR> (PySCF state=(0,1)), CSF term included, not multiplied by dE',
                          csf_term_norm=float(np.linalg.norm(csf)), energy_gap_Eh=de)
            else:
                state = 0 if q == 'grad_s0' else 1
                value = obj.kernel(state=state)
                extra = {}
                st['state'] = state
            value = np.asarray(value, dtype=float)
            st.update(complete=True, cg_converged=bool(obj.converged), cg_iterations=len(itlog),
                      lagrange_vector_norm=float(np.linalg.norm(obj.Lvec)) if obj.Lvec is not None else None,
                      wall_s=time.monotonic() - t0, cpu_s=C._cpu_s() - c0, peak_rss_gib=sampler.stage_max,
                      kernels=kernel_delta(k0), norm=float(np.linalg.norm(value)),
                      max_abs=float(np.max(np.abs(value))), translation_sum=value.sum(axis=0).tolist(),
                      lag_rtol=a.lag_rtol, lag_atol=a.lag_atol)
            st['effective_cores'] = st['cpu_s'] / max(st['wall_s'], 1e-9)
            atomic_savez(outnpz, value=value, coords_bohr=coords, atoms=np.array(atoms), quantity=np.array(q),
                         e_states=np.asarray(mc.e_states, float), **extra)
            st['path'] = str(outnpz)
            st['sha256'] = C.sha256(outnpz)
            if lfile.exists():
                lfile.unlink()
            C.log(q, 'done', {k: st[k] for k in ['cg_converged', 'cg_iterations', 'wall_s', 'peak_rss_gib', 'max_abs']})
            save()
            del obj
        done = all(R['stages'].get(q, {}).get('complete') for q in ['casscf'] + list(a.quantities))
        R['complete'] = bool(done)
        if done and a.drop_ci_at_end and cfile.exists():
            with np.load(cfile, allow_pickle=False) as z:
                keep = {k: np.array(z[k]) for k in z.files if not k.startswith('ci_')}
            atomic_savez(cfile, **keep)
            R['ci_vectors_dropped'] = True
    except Exception as exc:
        R.update(error=repr(exc), traceback=traceback.format_exc())
        C.log('FAILED', repr(exc))
    finally:
        attempt['end'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        attempt['wall_s'] = meter.elapsed()
        attempt['peak_rss_gib'] = max(sampler.global_max, C.peak_rss_gib())
        sampler.stop()
        save()
    return 0 if R.get('complete') else 1


if __name__ == '__main__':
    raise SystemExit(main())
