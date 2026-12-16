"""Shared helpers for the application drivers (S0/S1 optimisation, S1/S0 MECI,
S1 trajectory).  Light-weight: nothing here imports the engine; electronic
structure runs in child processes (refpoint.py, prod_driver.py, fci_check.py)
launched by elec.py.

Units: Bohr, Hartree, atomic time units (1 fs = 41.341373335 a.u.).
"""
from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import common as C  # noqa: E402

ROOT = C.ROOT
PY = sys.executable
FS_AU = 41.341373335            # a.u. of time per fs
AMU_ME = 1822.888486209         # electron masses per amu
BOHR_ANG = 0.529177210903
MASS_AMU = {'H': 1.00782503207, 'C': 12.0}

# --------------------------------------------------------------------------
# geometry analysis
# --------------------------------------------------------------------------


def carbon_chain(atoms):
    """Indices of the carbon backbone in chain order (polyene_geometry puts the
    carbons first, in chain order)."""
    idx = [i for i, a in enumerate(atoms) if a == 'C']
    if idx != list(range(len(idx))):
        raise ValueError('expected the carbon chain first, in order')
    return idx


def cc_bonds(atoms, coords):
    c = carbon_chain(atoms)
    return np.array([np.linalg.norm(coords[c[i + 1]] - coords[c[i]]) for i in range(len(c) - 1)])


def bla_delta(atoms, coords):
    """Hu & Chan (JCTC 2015) BLA function delta_n = (-1)^(n+1) (x_{n+1} - x_n),
    n = 1..Nbond-1, bond lengths x in Angstrom.  Positive along an S0-like
    (terminal double bond) pattern; negative = reversed bond order."""
    x = cc_bonds(atoms, coords) * BOHR_ANG
    n = np.arange(1, len(x))
    return ((-1.0) ** (n + 1)) * (x[1:] - x[:-1])


def planarity(coords):
    """RMS and max distance of the atoms from their best-fit plane (Bohr)."""
    X = coords - coords.mean(axis=0)
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    d = X @ vt[-1]
    return float(np.sqrt(np.mean(d ** 2))), float(np.max(np.abs(d)))


def geometry_summary(atoms, coords):
    b = cc_bonds(atoms, coords) * BOHR_ANG
    d = bla_delta(atoms, coords)
    rms, mx = planarity(coords)
    nb = len(b)
    mid = nb // 2
    return dict(cc_bonds_angstrom=b.tolist(), bla_delta_angstrom=d.tolist(),
                central_bond_angstrom=float(b[mid]),
                central_bla_angstrom=float(b[mid] - 0.5 * (b[mid - 1] + b[mid + 1])) if nb >= 3 else None,
                mean_bla_angstrom=float(np.mean(b[1::2]) - np.mean(b[0::2])),
                n_reversed_delta=int(np.sum(d < 0)),
                plane_rms_bohr=rms, plane_max_bohr=mx)


def masses_au(atoms):
    return np.array([MASS_AMU[a] * AMU_ME for a in atoms])


# --------------------------------------------------------------------------
# coordinate projectors (Cartesian, mass-unweighted)
# --------------------------------------------------------------------------


def rigid_basis(coords, planar=False):
    """Orthonormal basis (3N x k) of rigid translations + rotations.  With
    planar=True the molecule is taken to lie in the xy plane and the basis
    spans in-plane translations (x, y) and the rotation about z only; the
    out-of-plane (z) block is removed separately by planar_mask."""
    n = len(coords)
    com = coords.mean(axis=0)
    r = coords - com
    vecs = []
    axes = [0, 1] if planar else [0, 1, 2]
    for a in axes:
        t = np.zeros((n, 3)); t[:, a] = 1.0
        vecs.append(t.ravel())
    rot_axes = [np.array([0, 0, 1.0])] if planar else [np.eye(3)[k] for k in range(3)]
    for ax in rot_axes:
        vecs.append(np.cross(ax, r).ravel())
    B = np.array(vecs).T
    u, s, _ = np.linalg.svd(B, full_matrices=False)
    return u[:, s > 1e-8 * s.max()]


def internal_projector(coords, planar=False):
    """Projector onto the internal (non-rigid) Cartesian subspace; with
    planar=True also onto in-plane (x, y) displacements."""
    n = len(coords)
    P = np.eye(3 * n)
    if planar:
        mask = np.tile([1.0, 1.0, 0.0], n)
        P = np.diag(mask)
    R = rigid_basis(coords, planar=planar)
    P = P - R @ R.T
    return 0.5 * (P + P.T)


def model_hessian_rhf(atoms, coords, basis='sto-3g', threads=1):
    """RHF analytic Hessian (Eh/Bohr^2, 3N x 3N) used only as the initial
    quasi-Newton Hessian; cheap for STO-3G polyenes."""
    from pyscf import gto, scf, lib
    lib.num_threads(threads)
    mol = gto.M(atom=list(zip(atoms, coords)), unit='Bohr', basis=basis, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-10)
    h = mf.Hessian().kernel()
    n = len(atoms)
    H = h.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    return 0.5 * (H + H.T)


def regularize_hessian(H, P, floor=0.02, cap=5.0):
    """Project H onto the subspace P and clamp its eigenvalues to [floor, cap]
    inside that subspace (positive definite model for minimisation)."""
    Hp = P @ H @ P
    w, v = np.linalg.eigh(0.5 * (Hp + Hp.T))
    # eigenvectors inside the subspace: those with (P v) ~ v
    inside = np.einsum('ij,ij->j', v, P @ v) > 0.5
    w2 = np.where(inside, np.clip(w, floor, cap), 0.0)
    return (v * w2) @ v.T


def rfo_step(g, H, P, trust):
    """Rational-function-optimisation step restricted to the subspace P,
    scaled to the trust radius.  Returns (step, predicted energy change)."""
    gp = P @ g
    Hp = P @ H @ P
    w, v = np.linalg.eigh(0.5 * (Hp + Hp.T))
    inside = np.einsum('ij,ij->j', v, P @ v) > 0.5
    w, v = w[inside], v[:, inside]
    gt = v.T @ gp
    # augmented Hessian [[H g],[g 0]] in the eigenbasis
    m = len(w)
    A = np.zeros((m + 1, m + 1))
    A[:m, :m] = np.diag(w)
    A[:m, m] = gt
    A[m, :m] = gt
    ev, evec = np.linalg.eigh(A)
    x = evec[:, 0]
    if abs(x[m]) < 1e-12:
        st = -gt / np.maximum(np.abs(w), 1e-3)
    else:
        st = x[:m] / x[m]
    step = v @ st
    nrm = np.linalg.norm(step)
    if nrm > trust:
        step *= trust / nrm
    pred = float(gp @ step + 0.5 * step @ Hp @ step)
    return step, pred


def bfgs_update(H, s, y, P=None):
    """BFGS update of the Hessian (not inverse); skipped when curvature is
    not positive.  Returns (H_new, updated?)."""
    if P is not None:
        s, y = P @ s, P @ y
    sy = float(s @ y)
    if sy <= 1e-10 * max(np.linalg.norm(s) * np.linalg.norm(y), 1e-30):
        return H, False
    Hs = H @ s
    H = H + np.outer(y, y) / sy - np.outer(Hs, Hs) / float(s @ Hs)
    return 0.5 * (H + H.T), True


# --------------------------------------------------------------------------
# job control: deadline, stop flag, child processes with signal forwarding
# --------------------------------------------------------------------------


class Control:
    """Wall-clock deadline + signal state shared by a driver and its children.

    Forward stop signals to children and leave resumable files on disk.
    """

    def __init__(self, walltime_s, margin_s=600.0, run_dir=None):
        self.t0 = time.time()
        self.deadline = self.t0 + float(walltime_s) - float(margin_s) if walltime_s else None
        self.sig = None
        self.signals = []
        self.children = {}  # pid -> (Popen, kind)
        self.run_dir = Path(run_dir) if run_dir else None
        signal.signal(signal.SIGUSR1, self._handler)
        signal.signal(signal.SIGTERM, self._handler)

    def _handler(self, signum, frame):
        self.sig = int(signum)
        self.signals.append(int(signum))
        C.log(f'driver received signal {signum}; forwarding to children')
        for pid, (proc, kind) in list(self.children.items()):
            if proc.poll() is not None:
                continue
            try:
                if signum == signal.SIGTERM or kind == 'prod':
                    os.kill(pid, signum)
            except ProcessLookupError:
                pass

    def remaining(self):
        return None if self.deadline is None else self.deadline - time.time()

    @property
    def stopping(self):
        return self.sig is not None

    def run(self, cmds, envs, logs, kinds):
        """Run child commands concurrently; return exit codes (in order)."""
        procs = []
        for cmd, env, logf, kind in zip(cmds, envs, logs, kinds):
            fh = open(logf, 'a')
            fh.write(f'\n# {time.strftime("%Y-%m-%d %H:%M:%S")} {" ".join(map(str, cmd))}\n')
            fh.flush()
            p = subprocess.Popen([str(c) for c in cmd], env=env, stdout=fh, stderr=subprocess.STDOUT,
                                 start_new_session=True)
            self.children[p.pid] = (p, kind)
            procs.append((p, fh))
        codes = []
        for p, fh in procs:
            while True:
                try:
                    codes.append(p.wait())
                    break
                except InterruptedError:
                    continue
            fh.close()
            self.children.pop(p.pid, None)
        return codes


def child_env(threads):
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads), MKL_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', DMRG_RESPONSE_TIMING='1')
    return env


def load_json(path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text())


def save_npz_atomic(path, **arrays):
    path = Path(path)
    tmp = path.with_name(path.stem + '.tmp.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def xyz_block(atoms, coords, comment=''):
    lines = [str(len(atoms)), comment]
    for a, r in zip(atoms, np.asarray(coords) * BOHR_ANG):
        lines.append(f'{a:2s} {r[0]:15.8f} {r[1]:15.8f} {r[2]:15.8f}')
    return '\n'.join(lines) + '\n'


def finite(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)
