"""MPS operations that do not require a variational fit."""
from __future__ import annotations
import math
import numpy as np


def scale_mps_exact(driver, mps, scalar: float, *, tag: str):
    """Deep-copy an MPS and scale only its center tensor.

    Scalar multiplication preserves every virtual bond dimension and needs
    no compression or sweep convergence criterion. The caller owns the
    driver's active block2 memory frame. The source MPS is never modified.
    """
    value = float(scalar)
    if not math.isfinite(value):
        raise ValueError('MPS scale must be finite')
    if str(tag) == str(mps.info.tag):
        raise ValueError('Scaling output tag must differ from its source')
    out = driver.copy_mps(mps, tag=str(tag))
    if value == 1.0:
        return out
    center = int(out.center)
    if out.tensors[center] is None or np.asarray(out.tensors[center].data).size == 0:
        out.load_tensor(center)
    # Use the bound in-place operation: this backend's ``data`` property can
    # expose a NumPy copy, so mutating a slice need not alter the stored tensor.
    out.tensors[center].iscale(value)
    out.save_tensor(center)
    out.unload_tensor(center)
    out.save_data()
    return out
