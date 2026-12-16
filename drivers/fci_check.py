#!/usr/bin/env python
"""Independent dense check of one point (C4/C8 only): PySCF FCI-solver
SA-CASSCF (same root count, equal weights) started from the point's MPS
orbitals, analytic gradients of every state and the NAC (0,1) with
use_etfs=False, mult_ediff=False (the convention of the earlier FCI
comparisons).  Compares with the MPS derivatives given on the command line.

usage: fci_check.py --ref REFDIR --out FILE.json [--g0 npz] [--g1 npz] [--nac npz]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ref', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--g0', type=Path)
    p.add_argument('--g1', type=Path)
    p.add_argument('--nac', type=Path)
    a = p.parse_args()
    t0 = time.monotonic()
    from pyscf import gto, scf, mcscf
    from pyscf.nac.sacasscf import NonAdiabaticCouplings
    with np.load(a.ref / 'reference.npz', allow_pickle=False) as z:
        atoms = [str(x) for x in z['atoms'].tolist()]
        coords = np.array(z['coords_bohr'])
        mo = np.array(z['mo'])
        e_mps = np.array(z['e_states'])
        ncas, nelec = int(z['ncas']), tuple(map(int, z['nelecas']))
    if ncas > 8:
        raise SystemExit('dense check limited to <= 8 active orbitals')
    nr = len(e_mps)
    mol = gto.M(atom=list(zip(atoms, coords)), unit='Bohr', basis='sto-3g', spin=0, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    mc = mcscf.CASSCF(mf, ncas, nelec)
    mc.fix_spin_(ss=0)
    mc = mc.state_average_([1.0 / nr] * nr)
    mc.conv_tol = 1e-12
    mc.conv_tol_grad = 1e-8
    mc.max_cycle_macro = 200
    mc.ah_start_tol = 1e-10
    mc.ah_conv_tol = 1e-20
    mc.ah_lindep = 1e-24
    mc.fcisolver.conv_tol = 1e-12
    mc.fcisolver.conv_tol_residual = 1e-10
    mc.kernel(mo)
    out = dict(converged=bool(mc.converged), e_fci=np.asarray(mc.e_states).tolist(), e_mps=e_mps.tolist(),
               energy_max_diff=float(np.max(np.abs(np.asarray(mc.e_states) - e_mps))))
    go = mc.nuc_grad_method()
    go.conv_rtol = 1e-10
    go.conv_atol = 1e-12
    go.max_cycle = 200
    no = NonAdiabaticCouplings(mc)
    no.conv_rtol = 1e-10
    no.conv_atol = 1e-12
    no.max_cycle = 200
    ref = {'g0': go.kernel(state=0), 'g1': go.kernel(state=1),
           'nac': no.kernel(state=(0, 1), use_etfs=False, mult_ediff=False)}
    for k, path in [('g0', a.g0), ('g1', a.g1), ('nac', a.nac)]:
        if path is None or not Path(path).exists():
            continue
        with np.load(path, allow_pickle=False) as z:
            v = np.array(z['value'])
        out[k] = C.compare_to_target(v, ref[k], 'nac' if k == 'nac' else 'gradient')
    np.savez(a.out.with_suffix('.npz'), **ref, e_fci=np.asarray(mc.e_states))
    out['wall_s'] = time.monotonic() - t0
    C.write_json(a.out, out)
    print(json.dumps(out))


if __name__ == '__main__':
    main()
