"""Portable orchestration helpers; no changes to the frozen paper engine."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT
COMMIT = 'cb71f7f76522fc324809bb5e7200d1af1d2750dd'
EXPECTED_CRITERIA = {'orbital_gradient':1e-6,'root_norm':1e-8,'root_orthogonality':1e-6,
    'reference_energy_identity_Eh':1e-8,'response':1e-8,'higher_response':1e-6,
    'FCI_orbital_gradient':1e-8,'FCI_CI_residual_Eh':1e-8,'FCI_state_energy_difference_Eh':1e-8,
    'FCI_gradient_max_Eh_Bohr':1e-8,'FCI_nac_l2_Bohr_inv':1e-6}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, record):
    path = Path(path)
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def setup():
    pins = json.loads((ROOT / 'src/versions/cb71f7f.json').read_text())
    if pins['commit'] != COMMIT:
        raise RuntimeError('Wrong paper-engine identity')
    for name, expected in pins['files'].items():
        if sha(ROOT / name) != expected:
            raise RuntimeError('Frozen engine file changed: ' + name)
    sys.path[:0] = [str(ENGINE / 'src/versions/cb71f7f'),
                   str(ENGINE / 'src/dmrg_analytic_dev'),
                   str(ENGINE / 'sharc_interface'),
                   str(ENGINE / 'benchmarks/large_active_space')]


def load_input(path):
    import numpy as np
    path = Path(path).resolve()
    d = json.loads(path.read_text())
    if d['schema'] != 'jpc_c4_user_workflow_v1':
        raise ValueError('Unsupported input schema')
    if (d['basis'], d['charge'], d['spin'], d['ncas'], d['nelecas'], d['nroots']) != (
            'sto-3g', 0, 0, 4, [2, 2], 3):
        raise ValueError('This demonstrated example is limited to neutral singlet C4H6 CAS(4,4)/STO-3G')
    if d['weights'] != [1/3]*3 or d['geometry_unit'] != 'Angstrom':
        raise ValueError('Expected three equal state weights and Angstrom XYZ coordinates')
    if d['criteria'] != EXPECTED_CRITERIA:
        raise ValueError('This workflow requires the registered numerical acceptance thresholds unchanged')
    if not 0 < d['orbital_solver_target'] <= d['criteria']['orbital_gradient']:
        raise ValueError('Orbital solver target must be positive and no looser than the acceptance gate')
    if not 1 <= int(d['threads']) <= 4:
        raise ValueError('Example supports 1-4 CPU threads')
    geom = (path.parent / d['geometry']).resolve()
    if sha(geom) != d['geometry_sha256']:
        raise ValueError('Geometry hash differs from the explicit input')
    lines = geom.read_text().splitlines()
    if int(lines[0]) != 10 or len(lines[2:]) != 10:
        raise ValueError('Expected ten atoms')
    atoms = [r.split()[0] for r in lines[2:]]
    coords = np.array([[float(x) for x in r.split()[1:]] for r in lines[2:]])
    if atoms != ['C']*4 + ['H']*6 or coords.shape != (10,3) or not np.isfinite(coords).all():
        raise ValueError('Invalid C4H6 geometry')
    if np.max(np.abs(coords[:,2])) > 1e-12:
        raise ValueError('The pi-space selector requires the molecule in the xy plane')
    d['_input_sha256'] = sha(path)
    d['_geometry_sha256'] = sha(geom)
    return d, atoms, coords * 1.8897261246257702


def check(test, message):
    if not bool(test):
        raise RuntimeError(message)


def stage_main(worker):
    import argparse
    import resource
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--reference', type=Path)
    ap.add_argument('--exact', type=Path)
    ap.add_argument('--quantity', choices=['gradient','s1','nac'])
    a = ap.parse_args()
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    record = {'complete': False, 'passed': False, 'engine_commit': COMMIT,
              'production_dynamics_qualified': False}
    try:
        setup()
        d, atoms, coords = load_input(a.input)
        record.update(input_sha256=d['_input_sha256'], geometry_sha256=d['_geometry_sha256'])
        save(a.out/'result.json', record)
        worker(a,d,atoms,coords,record)
        record['complete'] = True
    except Exception as exc:
        record.update(passed=False, error=repr(exc), traceback=traceback.format_exc())
        print(traceback.format_exc(), flush=True)
    finally:
        record['wall_s'] = time.monotonic()-start
        record['max_rss_KiB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        save(a.out/'result.json',record)
    return 0 if record['complete'] and record['passed'] else 1
