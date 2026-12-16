"""Frozen exact-zero and dimension guards from isolated engine69068b6."""
from collections import Counter
import math
import numpy as np

def require_consistent_bonds(state):
    # Python tensor contractions may silently drop sectors without a partner.
    # Reject both missing sectors and inconsistent adjacent block dimensions.
    for i in range(state.n_sites - 1):
        left, right = {}, {}
        for block in state.tensors[i].blocks:
            left.setdefault(block.q_labels[-1], set()).add(int(block.reduced.shape[-1]))
        for block in state.tensors[i + 1].blocks:
            right.setdefault(block.q_labels[0], set()).add(int(block.reduced.shape[0]))
        if set(left) != set(right) or any(left[q] != right[q] or len(left[q]) != 1 for q in left):
            raise ValueError(f'Inconsistent imported MPS bond sectors/dimensions at bond {i}')

def require_shared_bond_dimensions(state):
    """Reject malformed dimensions independently of any exact-zero shortcut."""
    for i in range(state.n_sites - 1):
        left, right = {}, {}
        for block in state.tensors[i].blocks:
            left.setdefault(block.q_labels[-1], set()).add(int(block.reduced.shape[-1]))
        for block in state.tensors[i + 1].blocks:
            right.setdefault(block.q_labels[0], set()).add(int(block.reduced.shape[0]))
        if (any(len(d) != 1 for d in left.values())
                or any(len(d) != 1 for d in right.values())
                or any(left[q] != right[q] for q in set(left) & set(right))):
            raise ValueError(f'Inconsistent imported MPS shared bond dimensions at bond {i}')

def has_exact_zero_site(state):
    """A stored all-zero site proves an exact zero tensor network."""
    return any(all(np.count_nonzero(block.reduced) == 0 for block in tensor.blocks)
               for tensor in state.tensors)

def _sum_storage_bytes(states):
    """Storage of the block-diagonal sum before allocating its tensors."""
    bonds = [s.get_bond_dims() for s in states]
    joined = [sum((b[i] for b in bonds), Counter())
              for i in range(states[0].n_sites - 1)]
    total = 0
    for i in range(states[0].n_sites):
        shapes = {}
        for s in states:
            for b in s.tensors[i].blocks:
                shape = list(b.reduced.shape)
                if i:
                    shape[0] = joined[i-1][b.q_labels[0]]
                if i != s.n_sites - 1:
                    shape[-1] = joined[i][b.q_labels[-1]]
                shapes[b.q_labels] = (shape, b.reduced.dtype.itemsize)
        total += sum(math.prod(shape) * size for shape, size in shapes.values())
    return total
