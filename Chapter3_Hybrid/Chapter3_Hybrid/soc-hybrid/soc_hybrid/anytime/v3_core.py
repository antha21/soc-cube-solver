"""Pinned exact perimeter, replayable prefix shards and state-only upper-bound interface."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
from exact import BASE,digest
from perimeter import Branch,COUNTS,OUTCOMES,PerimeterCore,build
from states import ACTION_NAMES,decode,verify

FILTERS=json.loads((BASE/'boundary_sha256.json').read_text())
FIELDS=COUNTS+('filter_negative','filter_positive')
class Prefix(Branch):
    _fields_=[(k,C.c_uint64) for k in FIELDS[-2:]]

def boundary(directory,radius):
    path=Path(directory)/f'F{radius}.bin'
    expected=FILTERS[str(radius)]
    if path.exists():
        if digest(path)!=expected:raise ValueError('boundary digest mismatch')
        return path
    name='build_boundary'+('.exe' if os.name=='nt' else '')
    exe=next((BASE/d/name for d in ('build-v4/Release','build-v4','build-v3/Release','build-v3') if (BASE/d/name).is_file()),None)
    if not exe:raise FileNotFoundError('build the build_boundary target')
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,suffix='.partial');os.close(fd)
    try:
        subprocess.run([str(exe),str(radius),tmp],check=True)
        if digest(tmp)!=expected:raise ValueError('generated boundary digest mismatch')
        os.replace(tmp,path)
    finally:Path(tmp).unlink(missing_ok=True)
    return path

class V3Core(PerimeterCore):
    def __init__(self,pdb,balls,radius,threads,filters=BASE/'boundary-cache',tt_mib=512,*,v4=False):
        if not 0<=tt_mib<=2048:raise ValueError('invalid TT size')
        path=Path(filters)/f'F{radius+1}.bin'
        if digest(path)!=FILTERS[str(radius+1)]:raise ValueError('untrusted boundary filter')
        super().__init__(pdb,balls,radius,threads,v3=True,v4=v4)
        self.aux=self.phase=None
        a=self.api;ptr=C.c_void_p
        a.open_v3.argtypes=[C.c_int,C.c_char_p,C.c_uint];a.open_v3.restype=ptr
        a.close_v3.argtypes=[ptr];a.close_v3.restype=None
        a.batch_suffix.argtypes=[ptr,ptr,C.c_size_t,ptr,ptr]
        a.contour_v3.argtypes=[ptr,ptr,ptr,C.c_char_p,C.c_int,C.c_double,C.c_int,C.POINTER(C.c_uint64),C.POINTER(Prefix),C.POINTER(C.c_int)]
        a.open_phase.argtypes=[];a.open_phase.restype=ptr
        a.close_phase.argtypes=[ptr];a.close_phase.restype=None
        a.phase_upper.argtypes=[ptr,C.c_char_p,C.c_int,C.c_double,ptr,C.POINTER(C.c_uint64)]
        self.aux=a.open_v3(radius,os.fsencode(path.resolve()),tt_mib)
        if not self.aux:
            self.close();raise RuntimeError(a.last_error().decode())
        self.perimeter.update(format='SOC-V3-prefix2',boundary_sha256=FILTERS[str(radius+1)],tt_mib=tt_mib)
    def suffixes(self,m):
        m=np.ascontiguousarray(m,dtype=np.uint8)
        if m.ndim!=2 or m.shape[1]!=41:raise ValueError('expected packed frontier')
        n=len(m);ds=np.empty(n,np.int8);paths=np.empty((n,7),np.uint8)
        if self.api.batch_suffix(self.ball,m.ctypes.data,n,ds.ctypes.data,paths.ctypes.data)<0:raise RuntimeError(self.api.last_error().decode())
        return ds,paths
    def phase_path(self,raw,cutoff,deadline):
        decode(raw)
        if not self.phase:
            self.phase=self.api.open_phase()
            if not self.phase:raise RuntimeError(self.api.last_error().decode())
        left=deadline-time.perf_counter()
        if left<=0:return None,0
        path=(C.c_uint8*65)();visits=C.c_uint64()
        n=self.api.phase_upper(self.phase,raw,cutoff,left,path,C.byref(visits))
        if n< -1:raise RuntimeError(self.api.last_error().decode())
        if n<0:return None,visits.value
        moves=[ACTION_NAMES[a] for a in path[:n]];verify(raw,moves)
        return moves,visits.value
    def search(self,raw,bound,seconds,nodes=None,tt=0,orders=b'',caps=None):
        decode(raw)
        if orders:raise ValueError('V3 uses canonical move ordering')
        if caps is not None and (len(caps) not in (1,270) or any(not 0<=n<2**64 for n in caps)):raise ValueError('invalid prefix limits')
        limits=(C.c_uint64*270)(*caps) if caps is not None else None
        jobs=(Prefix*270)();used=C.c_int();start=time.perf_counter()
        n=self.api.contour_v3(self.ptr,self.ball,self.aux,raw,bound,max(0.,seconds),self.threads,limits,jobs,C.byref(used))
        if n<0:raise RuntimeError(self.api.last_error().decode())
        if caps is not None and n!=len(caps):raise ValueError('prefix coverage mismatch')
        rows=[];paths=[]
        for b in jobs[:n]:
            path=[ACTION_NAMES[a] for a in b.path[:b.length]] if b.status==1 else None
            if path is not None:verify(raw,path);paths.append(path)
            rows.append(dict(outcome=OUTCOMES[b.status],solution=path,**{k:getattr(b,k) for k in FIELDS}))
        outcome='found' if paths else 'exhausted' if all(r['outcome']=='exhausted' for r in rows) else 'interrupted'
        return dict(bound=bound,outcome=outcome,solution=min(paths,key=lambda p:(len(p),p)) if paths else None,
                    seconds=time.perf_counter()-start,actual_threads=used.value,branches=rows,
                    **{k:sum(r[k] for r in rows) for k in FIELDS if k!='trace'})
    def close(self):
        if self.phase:self.api.close_phase(self.phase);self.phase=None
        if self.aux:self.api.close_v3(self.aux);self.aux=None
        super().close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--ball-dir',type=Path,default=BASE/'balls');p.add_argument('--boundary-dir',type=Path,default=BASE/'boundary-cache')
    p.add_argument('--radius',type=int,choices=range(8),default=7);a=p.parse_args()
    print(build(a.ball_dir,a.radius));print(boundary(a.boundary_dir,a.radius+1))
