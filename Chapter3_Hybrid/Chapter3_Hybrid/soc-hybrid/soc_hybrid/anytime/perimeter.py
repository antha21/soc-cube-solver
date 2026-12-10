"""Exact, pinned reverse ball and branch-replay ABI for hybrid_v2."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from exact import BASE, Core, digest
from states import ACTION_NAMES, decode, verify

PINS = json.loads((BASE / 'ball_sha256.json').read_text())
COUNTS = ('nodes','pdb_cut','tt_cut','canonical_cut','expanded','ball_tests','ball_cut','trace')
OUTCOMES = ('exhausted','found','interrupted')
class Branch(C.Structure):
    _fields_ = ([(k,C.c_uint64) for k in COUNTS] + [('status',C.c_int),('length',C.c_int),
                                                     ('path',C.c_uint8*65)])
def ball_file(directory, radius):
    return Path(directory) / f'B{radius}.bin'

def build(directory,radius):
    pin=PINS[str(radius)]
    path=ball_file(directory,radius)
    if path.exists():
        if digest(path)!=pin:raise ValueError(f'Existing ball digest mismatch: {path}')
        return path
    path.parent.mkdir(parents=True,exist_ok=True)
    name='build_ball.exe' if os.name=='nt' else 'build_ball'
    exe=next((p for p in (BASE/'build-v4/Release'/name,BASE/'build-v4'/name,BASE/'build-v2/Release'/name,BASE/'build-v2'/name,BASE/'build-v3/Release'/name,BASE/'build-v3'/name) if p.is_file()),None)
    if not exe:raise FileNotFoundError('Build the build_ball target in build-v2')
    fd,tmp=tempfile.mkstemp(dir=path.parent,suffix='.partial');os.close(fd)
    try:
        subprocess.run([str(exe),str(radius),tmp],check=True)
        if digest(tmp)!=pin:raise ValueError('BFS build differs from pinned table')
        os.replace(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return path

class PerimeterCore(Core):
    def __init__(self,pdb,directory,radius,threads,*,v3=False,v4=False):
        if str(radius) not in PINS or not 1<=threads<=18:raise ValueError('invalid ball radius or thread count')
        path=ball_file(directory,radius)
        if digest(path)!=PINS[str(radius)]:raise ValueError('Untrusted goal ball')
        super().__init__(pdb,v2=True,v3=v3,v4=v4)
        api=self.api
        api.open_ball.argtypes=[C.c_int,C.c_char_p];api.open_ball.restype=C.c_void_p
        api.close_ball.argtypes=[C.c_void_p];api.close_ball.restype=None
        api.parallel_contour.argtypes=[C.c_void_p,C.c_void_p,C.c_char_p,C.c_int,C.c_double,
            C.c_uint64,C.c_uint,C.c_int,C.POINTER(C.c_uint64),C.POINTER(Branch),C.POINTER(C.c_int)]
        api.ball_distances.argtypes=[C.c_void_p,C.c_char_p,C.c_size_t,C.POINTER(C.c_int8)]
        api.ball_distances.restype=None
        self.ball=api.open_ball(radius,os.fsencode(path.resolve()))
        if not self.ball:raise RuntimeError(api.last_error().decode())
        self.pdb_directory=pdb
        self.threads=threads
        self.perimeter=dict(format='SOC-BFS-v1',radius=radius,sha256=PINS[str(radius)],threads=threads)
    def distances(self,states):
        for state in states:decode(state)
        out=(C.c_int8*len(states))()
        self.api.ball_distances(self.ball,b''.join(states),len(states),out)
        return list(out)
    def search(self,raw,bound,seconds,nodes,tt,orders=b'',caps=None):
        decode(raw)
        if orders or not 0<=nodes<2**64 or not 0<=tt<=10000000:raise ValueError('invalid v2 search configuration')
        if caps is not None and (len(caps) not in (1,18) or any(not 0<=n<2**64 for n in caps)):
            raise ValueError('invalid branch replay budgets')
        limits=(C.c_uint64*18)(*caps) if caps is not None else None
        branches=(Branch*18)();workers=C.c_int();start=time.perf_counter()
        jobs=self.api.parallel_contour(self.ptr,self.ball,raw,bound,max(0,seconds),nodes,tt,
            self.threads,limits,branches,C.byref(workers))
        if jobs<0:raise RuntimeError(self.api.last_error().decode())
        rows=[];paths=[]
        for b in branches[:jobs]:
            path=[ACTION_NAMES[a] for a in b.path[:b.length]] if b.status==1 else None
            if path is not None:verify(raw,path);paths.append(path)
            rows.append(dict(outcome=OUTCOMES[b.status],solution=path,**{k:getattr(b,k) for k in COUNTS}))
        path=min(paths,key=len) if paths else None
        outcome='found' if paths else 'exhausted' if all(r['outcome']=='exhausted' for r in rows) else 'interrupted'
        return dict(bound=bound,outcome=outcome,solution=path,seconds=time.perf_counter()-start,
                    actual_threads=workers.value,branches=rows,
                    **{k:sum(r[k] for r in rows) for k in COUNTS if k!='trace'})
    def close(self):
        if self.ball:self.api.close_ball(self.ball);self.ball=None
        super().close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--radius',type=int,choices=range(8),default=7)
    p.add_argument('--ball-dir',type=Path,default=BASE/'balls');a=p.parse_args();print(build(a.ball_dir,a.radius))
