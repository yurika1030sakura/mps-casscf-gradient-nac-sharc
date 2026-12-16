"""Unit Cartesian directions for the polyene finite differences."""
import numpy as np


def _carbon_indices(symbols):
    return [i for i, s in enumerate(symbols) if s == "C"]


def bla_direction(coords_bohr, carbon_indices):
    """Normalized bond-length-alternation Cartesian direction (natom, 3)."""
    q = np.zeros_like(coords_bohr)
    for k, (i, j) in enumerate(zip(carbon_indices[:-1], carbon_indices[1:])):
        u = coords_bohr[j] - coords_bohr[i]
        u = u / np.linalg.norm(u)
        s = 1.0 if k % 2 == 0 else -1.0
        q[i] -= s * u
        q[j] += s * u
    q -= q.mean(axis=0)            # project out translation
    n = np.linalg.norm(q)
    return q / n if n > 0 else q


def stretch_direction(coords_bohr, i, j):
    """Normalized stretch of the i-j bond (natom, 3)."""
    q = np.zeros_like(coords_bohr)
    u = coords_bohr[j] - coords_bohr[i]
    u = u / np.linalg.norm(u)
    q[i] -= u
    q[j] += u
    q -= q.mean(axis=0)
    return q / np.linalg.norm(q)


def named_directions(symbols, coords_bohr):
    c = _carbon_indices(symbols)
    mid = len(c) // 2
    dirs = {"bla": bla_direction(coords_bohr, c)}
    if len(c) >= 2:
        dirs["central_cc"] = stretch_direction(coords_bohr, c[mid - 1], c[mid])
    if len(c) >= 4:
        dirs["single_cc"] = stretch_direction(coords_bohr, c[mid], c[mid + 1])
    return dirs
