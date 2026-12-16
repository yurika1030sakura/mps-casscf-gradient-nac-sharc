#!/usr/bin/env python
"""P1/P2 COPY of tools/chain.py: runs prod steps with prod_driver_p1.py and treats stop_reason
"stalled" (response bond-dimension floor) as finished.  Otherwise unchanged.

Run a multi-step plan inside ONE Slurm job; every rerun (requeue/resubmit) skips
finished steps and resumes unfinished response solves from their last checkpoint.

usage: chain.py PLAN.json [--walltime-s S]

PLAN = {"name": ..., "steps": [
  {"name": "ref", "type": "cmd", "cmd": [...], "done": {"json": PATH, "keys": {"complete": true, "pass": true}},
   "needs": [], "on_fail": "stop"|"continue"},
  {"name": "dmrg_s0", "type": "prod", "out": DIR, "args": [prod_driver args, no --out/--warm-start/--walltime-s],
   "warm_from": null | "<prod step name>", "needs": ["ref"]}, ...]}

prod steps: attempt directories DIR, DIR_r1, DIR_r2, ...  A step is done when its latest
attempt has complete=true and stop_reason in {converged, max_iter, derivative_converged}.
Otherwise a new attempt is started, warm-started from the newest checkpoint of the
previous attempt (or, for a first attempt, from the final checkpoint of 'warm_from').
SIGUSR1/SIGTERM are forwarded to the running child; no new step starts afterwards.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
TOOLS = Path(__file__).resolve().parent
GOOD_STOPS = {'converged', 'max_iter', 'derivative_converged', 'stalled'}
STATE = dict(child=None, stop=None)


def log(*a):
    print(time.strftime('[%Y-%m-%d %H:%M:%S] chain:'), *a, flush=True)


def handler(sig, frame):
    STATE['stop'] = sig
    ch = STATE['child']
    log(f'signal {sig}; forwarding to child and stopping after it')
    if ch is not None and ch.poll() is None:
        try:
            ch.send_signal(signal.SIGUSR1 if sig == signal.SIGUSR1 else signal.SIGTERM)
        except Exception:
            pass


def jload(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def attempts(out):
    out = Path(out)
    res = [out] + sorted((p for p in out.parent.glob(out.name + '_r*') if p.is_dir()),
                         key=lambda p: int(p.name.rsplit('_r', 1)[1]))
    return [p for p in res if p.exists()]


def latest_checkpoint(d):
    ck = sorted((Path(d) / 'checkpoints').glob('iter_*'))
    ck = [c for c in ck if (c / 'finalresp.npz').exists() and (c / 'response_mps.tar.gz').exists()]
    return ck[-1] if ck else None


def prod_done(step):
    at = attempts(step['out'])
    if not at:
        return False
    r = jload(at[-1] / 'result.json') or {}
    return bool(r.get('complete') and r.get('stop_reason') in GOOD_STOPS and (at[-1] / 'derivative.npz').exists())


def cmd_done(step):
    d = step.get('done')
    if not d:
        return False
    r = jload(d['json'])
    if r is None:
        return False
    return all(r.get(k) == v for k, v in d.get('keys', {}).items())


def is_done(step):
    return prod_done(step) if step['type'] == 'prod' else cmd_done(step)


def run_child(cmd, logdir, name):
    logdir = Path(logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    log(f'start {name}:', ' '.join(map(str, cmd)))
    t0 = time.monotonic()
    with open(logdir / f'{name}.stdout.log', 'a') as fo, open(logdir / f'{name}.stderr.log', 'a') as fe:
        fo.write(f"\n===== {time.strftime('%Y-%m-%dT%H:%M:%S')} job={os.environ.get('SLURM_JOB_ID')} =====\n")
        fo.flush()
        ch = subprocess.Popen([str(c) for c in cmd], stdout=fo, stderr=fe)
        STATE['child'] = ch
        rc = ch.wait()
        STATE['child'] = None
    log(f'end {name}: rc={rc} wall={time.monotonic() - t0:.0f}s')
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('plan', type=Path)
    ap.add_argument('--walltime-s', type=float, default=None)
    a = ap.parse_args()
    t_start = time.monotonic()
    signal.signal(signal.SIGUSR1, handler)
    signal.signal(signal.SIGTERM, handler)
    plan = json.loads(a.plan.read_text())
    steps = {s['name']: s for s in plan['steps']}
    logdir = a.plan.parent / 'chain_logs'
    status = dict(plan=str(a.plan), job=os.environ.get('SLURM_JOB_ID'), started=time.strftime('%Y-%m-%dT%H:%M:%S'),
                  steps={})
    sfile = a.plan.parent / 'CHAIN_STATUS.json'

    def save():
        tmp = sfile.with_suffix('.tmp')
        tmp.write_text(json.dumps(status, indent=1) + '\n')
        os.replace(tmp, sfile)
    failed = set()
    for s in plan['steps']:
        name = s['name']
        if STATE['stop']:
            status['steps'][name] = 'not started (signal)'
            continue
        if is_done(s):
            log(f'{name}: already done')
            status['steps'][name] = 'done (earlier)'
            save()
            continue
        missing = [n for n in s.get('needs', []) if not is_done(steps[n])]
        if missing:
            log(f'{name}: skipped, needs {missing}')
            status['steps'][name] = f'skipped: needs {missing}'
            save()
            continue
        if a.walltime_s and s.get('min_remaining_s'):
            left = a.walltime_s - (time.monotonic() - t_start)
            if left < s['min_remaining_s']:
                log(f'{name}: not started, {left:.0f}s left < {s["min_remaining_s"]}s')
                status['steps'][name] = 'not started (walltime)'
                save()
                continue
        if s['type'] == 'cmd':
            rc = run_child(s['cmd'], logdir, name)
            ok = rc == 0 and is_done(s)
        else:
            at = attempts(s['out'])
            warm = None
            if at:
                warm = latest_checkpoint(at[-1])
                newdir = Path(f"{s['out']}_r{len(at)}")
                if warm is None and len(at) >= 2:
                    warm = latest_checkpoint(at[-2])
            else:
                newdir = Path(s['out'])
                if s.get('warm_from'):
                    src = attempts(steps[s['warm_from']]['out'])
                    for d in reversed(src):
                        warm = latest_checkpoint(d)
                        if warm:
                            break
            cmd = [PY, TOOLS / 'prod_driver_p1.py'] + list(s['args']) + ['--out', newdir]
            if warm is not None:
                cmd += ['--warm-start', warm]
            if a.walltime_s:
                left = a.walltime_s - (time.monotonic() - t_start) - 120
                cmd += ['--walltime-s', f'{max(left, 600):.0f}']
            rc = run_child(cmd, logdir, name)
            ok = prod_done(s)
        status['steps'][name] = 'done' if ok else f'failed/incomplete (rc={rc})'
        save()
        if not ok:
            failed.add(name)
            if s.get('on_fail', 'continue') == 'stop':
                log(f'{name} failed; stopping chain')
                break
    status['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    status['all_done'] = all(is_done(s) for s in plan['steps'])
    save()
    log('all done' if status['all_done'] else f"incomplete: {[k for k, v in status['steps'].items() if not v.startswith('done')]}")
    return 0 if status['all_done'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
