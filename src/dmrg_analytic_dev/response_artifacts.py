"""Save a response iterate so failed or expensive solves can be inspected."""
from pathlib import Path
import hashlib
import numpy as np


def save_response_vector(obj, vector, directory, *, prefix):
    if prefix not in {'INITIALRESP', 'FINALRESP'}:
        raise ValueError('Unsupported response artifact prefix')
    directory=Path(directory);tags=[]
    with obj._use_su2_frame():
        for i,ci in enumerate(vector.ci_mps):
            tag=f'{prefix}CI{i}'
            copied=obj._copy_mps(ci,tag=tag);copied.save_data();tags.append(tag)
    path=directory/f'{prefix.lower()}.npz'
    np.savez(path,kappa=vector.kappa)
    return {'complete':True,'kappa_file':path.name,'kappa_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'ci_tags':tags,'meaning':'Response iterate only; downstream use requires a fresh certificate.'}
