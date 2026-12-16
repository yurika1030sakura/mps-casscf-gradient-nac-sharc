"""Polyene geometry, determinant count, pi orbital selection and DMRG configuration."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
DEV = _HERE.parents[1] / "src" / "dmrg_analytic_dev"
SHARC = _HERE.parents[1] / "sharc_interface"
for p in (str(DEV), str(SHARC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from pyscf import gto, scf
from pyscf.mcscf import avas
import fd_validation as fdv

ANG = 1.8897261246257702


def polyene_geometry(n_carbon):
    """All-trans C(n)H(n+2) with explicit bond-length alternation (Angstrom).

    Not geometry-optimized: a chemically reasonable bond-length-alternated
    structure used purely as a derivative-validation point. Analytic
    derivatives are local and do not require an equilibrium geometry.
    """
    r_double = 1.34
    r_single = 1.46
    r_ch = 1.09
    tilt = math.radians(30.0)        # bond +-30 deg from x -> 120 deg backbone
    # carbon backbone: exact bond vectors, alternating length and +-tilt (trans)
    carbons = [(0.0, 0.0)]
    x, y = 0.0, 0.0
    for i in range(n_carbon - 1):
        bond = r_double if i % 2 == 0 else r_single
        ang = tilt if i % 2 == 0 else -tilt
        x += bond * math.cos(ang)
        y += bond * math.sin(ang)
        carbons.append((x, y))
    atoms = [("C", (cx, cy, 0.0)) for (cx, cy) in carbons]
    # one in-plane H per backbone carbon, pointing away from the chain (outward
    # normal of the local kink); terminal carbons get a second H along the axis
    for i, (cx, cy) in enumerate(carbons):
        hy = cy + (-r_ch if (i % 2 == 0) else r_ch)
        atoms.append(("H", (cx, hy, 0.0)))
    x0, y0 = carbons[0]
    atoms.append(("H", (x0 - r_ch * math.cos(tilt), y0 + r_ch * math.sin(tilt), 0.0)))
    xN, yN = carbons[-1]
    sgnN = 1.0 if (n_carbon - 1) % 2 == 0 else -1.0
    atoms.append(("H", (xN + r_ch * math.cos(tilt), yN + sgnN * r_ch * math.sin(tilt), 0.0)))
    return atoms


def det_dim(ncas, nelec):
    na, nb = nelec
    return math.comb(ncas, na) * math.comb(ncas, nb)


def select_pi_active(mol, mf, n_pi):
    """Select exactly the n_pi pi MOs of a planar (z=0) polyene.

    For a molecule in the xy-plane, sigma and pi orbitals separate by mirror
    symmetry: pi MOs are built from C 2pz AOs and have ~zero weight on every
    other AO.  We rank MOs by their Mulliken population on C-pz AOs, take the
    n_pi most-pi ones, and reorder them into the active window so the result is
    an exact CAS(n_pi, n_pi) pi space (n_pi/2 occupied -> n_pi electrons).

    Returns (ncas, nelecas, mo_init) with the same contract as avas.avas.
    """
    mo = mf.mo_coeff
    S = mf.get_ovlp()
    labels = mol.ao_labels()
    cpz = []
    for i, lab in enumerate(labels):
        tok = lab.split()                      # e.g. ['0', 'C', '2pz']
        if len(tok) >= 3 and tok[1] == "C" and tok[2].endswith("pz"):
            cpz.append(i)
    if not cpz:
        raise RuntimeError("no C-pz AOs found for pi-space selection")
    Smo = S @ mo
    pi_char = np.einsum("ai,ai->i", mo[cpz, :], Smo[cpz, :])  # Mulliken pop on Cpz
    mo_energy = mf.mo_energy

    # sigma-pi separation is essentially binary (pi_char ~ 1 or ~ 0); the pi
    # MOs are exactly those dominated by C-pz character.
    pi_idx = [i for i in range(mo.shape[1]) if pi_char[i] > 0.5]
    if len(pi_idx) != n_pi:
        raise RuntimeError(
            f"expected {n_pi} pi MOs from C-pz character, found {len(pi_idx)} "
            f"(min-basis assumption broken?)"
        )
    sigma_idx = [i for i in range(mo.shape[1]) if i not in pi_idx]

    # The active space is the full pi block; the electron count is fixed by the
    # molecule (each sp2 carbon donates one pi electron), independent of any
    # HF sigma/pi level crossing.  ncore is the number of doubly-occupied sigma
    # orbitals implied by that electron count.
    nelecas = n_pi
    ncore = (mol.nelectron - nelecas) // 2
    if (mol.nelectron - nelecas) % 2 != 0:
        raise RuntimeError("odd core electron count; check pi electron number")

    sigma_sorted = sorted(sigma_idx, key=lambda i: mo_energy[i])
    pi_sorted = sorted(pi_idx, key=lambda i: mo_energy[i])
    core = sigma_sorted[:ncore]
    vir_sigma = sigma_sorted[ncore:]
    new_order = core + pi_sorted + vir_sigma          # active = pi block
    if len(new_order) != mo.shape[1]:
        raise RuntimeError("MO reordering lost columns")
    mo_init = mo[:, new_order]
    ncas = n_pi
    return ncas, nelecas, mo_init


FCI_THRESHOLD = 5.0e7      # det dim above which FCI / FCI-overlap is infeasible
H_SCAN = (2.0e-3, 1.0e-3, 5.0e-4)


def beyond_fci_solver_cfg(ncas, bond_dim, threads, stack_mem_mb):
    """Solver config whose DMRG build never requests a dense CI readout.

    The build is MPS-native at EVERY size.  The old ncas<16 branch kept a
    per-macro mps_to_fci_generic conversion that materialises a dense FCI vector
    twice per macro per root (~95 MB/root at CAS(14,14)) -- that is what hung the
    C10/C14 builds for >10 h, not a true deadlock.  Nothing in the directional-FD,
    analytic-response, or cross-geometry-overlap path needs a dense CI; the FCI
    determinant cross-check (run_beyond_fci_nac) builds its own separate FCI
    solver where it is actually required.  So keep the build MPS-native at all n.
    """
    cfg = dict(fdv.DEFAULT_SOLVER_CFG)
    cfg.update(bond_dim=bond_dim, n_sweeps=30, sweep_tol=1.0e-9,
               n_threads=int(threads), stack_mem_mb=int(stack_mem_mb),
               dmrg_symm_su2=True, force_dmrg=True,
               mps_native_rdms=True, skip_kernel_fci_conversion=True)
    return cfg
