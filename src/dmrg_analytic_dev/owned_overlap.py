"""Release only private overlap copies after a successful finite contraction.

No wildcard deletion, caller-file removal, MPS truncation, or amplitude change.
Copies are retained on every contraction/validation failure for diagnosis.
"""
from pathlib import Path
import math,stat,uuid

def native_paths(driver,state,tag):
    if state.info.tag!=tag or not tag or '/' in tag or '\\' in tag:
        raise ValueError('Native tag identity changed')
    scratch=Path(driver.scratch).resolve()
    paths=[Path(state.get_filename(i)) for i in range(-1,state.n_sites)]
    paths.extend(Path(state.info.get_filename(left,i)) for left in (False,True)
                 for i in range(state.n_sites+1))
    paths.append(scratch/(tag+'-mps_info.bin'))
    for path in paths:
        if path.parent.resolve()!=scratch:
            raise ValueError('Native artifact lies outside its scratch directory')
        if '.'+tag+'.' not in path.name and path.name!=tag+'-mps_info.bin':
            raise ValueError('Native filename does not match its exact owner tag')
    return sorted(set(paths))

def owned_overlap(obj,bra,ket):
    driver=obj._driver_su2
    if getattr(driver,'mpi',None) is not None:
        raise ValueError('Private overlap cleanup currently supports a single MPI rank only')
    stats=getattr(obj,'_owned_overlap_statistics',None)
    if stats is None:
        stats=dict(successful_calls=0,preserved_failed_calls=0,unlinked_files=0,
            unlinked_logical_file_bytes=0,physical_disk_bytes_freed_not_measured=True)
        obj._owned_overlap_statistics=stats
    tags=['OWNED-OV-BRA-'+uuid.uuid4().hex,'OWNED-OV-KET-'+uuid.uuid4().hex]
    if any(t in (bra.info.tag,ket.info.tag) for t in tags):
        raise ValueError('Private tag aliases caller state')
    with obj._use_su2_frame():
        protected=set(native_paths(driver,bra,bra.info.tag)+native_paths(driver,ket,ket.info.tag))
        copies=[]
        try:
            for source,tag in zip((bra,ket),tags):
                copied=obj._copy_mps(source,tag)
                if copied is source or copied.info.tag!=tag:
                    raise ValueError('Copy did not retain private ownership')
                copies.append(copied)
            copies=[driver.adjust_mps(c,dot=1)[0] for c in copies]
            value=float(driver.expectation(copies[0],obj._identity(),copies[1],iprint=0))
            if not math.isfinite(value):raise FloatingPointError('Nonfinite overlap; private inputs retained')
            paths=set()
            for state,tag in zip(copies,tags):paths.update(native_paths(driver,state,tag))
            if paths & protected:raise ValueError('Cleanup would touch caller artifacts')
            existing=[]
            # Validate the complete exact-file list before removing any file.
            for path in sorted(paths):
                try:info=path.lstat()
                except FileNotFoundError:continue
                if not (stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode)):
                    raise ValueError('Unexpected private artifact type')
                existing.append((path,info.st_size))
        except BaseException:
            stats['preserved_failed_calls']+=1
            obj._owned_overlap_last_failed_tags=tags
            raise
        # Removing a private symbolic/hard link never follows it to the source.
        for path,size in existing:
            path.unlink();stats['unlinked_files']+=1;stats['unlinked_logical_file_bytes']+=size
        stats['successful_calls']+=1
        return value
