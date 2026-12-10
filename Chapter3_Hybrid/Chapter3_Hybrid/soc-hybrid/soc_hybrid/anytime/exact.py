"""Python boundary for the deterministic native, single-contour proof engine."""
import ctypes as C
import hashlib,json,sys,time
from pathlib import Path
from states import decode,verify,yaw,ACTION_NAMES
BASE=Path(__file__).resolve().parent
HASHES={'corner_center':'7ef556b457ccaa24f3afb618c2a5bee2aa32c90ee93d4365d5402e38c0aaeec6','edge':'a17c2e113cdc363eb69578969ffa8424ca58cc3361dce18dd37945d279d15d42'}
CHECKPOINT='dc17dc1f98f512aeee97e735bd7db6c5ba663af16d3d1e68d0f55d0aecf571f0'
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
class Stats(C.Structure):
    _fields_=[(k,C.c_uint64) for k in ('nodes','pdb_cut','tt_cut','canonical_cut','expanded','leaf','trace')]
class Core:
    def __init__(self,pdb,*,v2=False,v3=False,v4=False):
        for key,h in HASHES.items():
            if digest(Path(pdb)/(key+'.pdb'))!=h:raise ValueError('frozen PDB hash mismatch: '+key)
        ext='soc_contour.dll' if sys.platform=='win32' else 'libsoc_contour.so'
        if v4:ext=ext.replace('soc_contour','soc_contour_v4')
        elif v3:ext=ext.replace('soc_contour','soc_contour_v3')
        elif v2:ext=ext.replace('soc_contour','soc_contour_v2')
        roots=['build-v4/Release','build-v4','build-v3/Release','build-v3','build-v2/Release','build-v2'] + ([] if v2 else ['build/Release','build'])
        libpath=next((BASE/r/ext for r in roots if (BASE/r/ext).is_file()),None)
        if not libpath: raise FileNotFoundError('Build the CMake target soc_contour first')
        self.binary_sha=digest(libpath)
        self.api=C.CDLL(str(libpath));l=self.api
        l.open_tables.argtypes=[C.c_char_p];l.open_tables.restype=C.c_void_p;l.last_error.restype=C.c_char_p
        l.close_tables.argtypes=[C.c_void_p];l.close_tables.restype=None
        l.root_bounds.argtypes=[C.c_void_p,C.c_char_p,C.POINTER(C.c_int)]
        l.contour.argtypes=[C.c_void_p,C.c_char_p,C.c_int,C.c_double,C.c_uint64,C.c_uint,C.c_char_p,C.c_uint,C.POINTER(C.c_uint8),C.POINTER(C.c_int),C.POINTER(Stats)]
        self.ptr=l.open_tables(str(Path(pdb).resolve()).encode())
        if not self.ptr:raise RuntimeError(l.last_error().decode())
    def bounds(self,raw,rotations=False):
        decode(raw);out=[]
        for i in range(4 if rotations else 1):
            b=(C.c_int*4)();self.api.root_bounds(self.ptr,raw,b);out.append(list(b))
            if rotations and i<3:raw=yaw(raw)
        return out
    def search(self,raw,bound,seconds,nodes,tt,orders):
        decode(raw);s=Stats();path=(C.c_uint8*65)();n=C.c_int()
        if len(orders)%18:raise ValueError('order rows must contain 18 actions')
        t=time.perf_counter()
        status=self.api.contour(self.ptr,raw,bound,max(0,seconds),nodes,tt,orders,len(orders)//18,path,C.byref(n),C.byref(s))
        if status<0:raise RuntimeError(self.api.last_error().decode())
        return dict(bound=bound,outcome=['exhausted','found','interrupted'][status],seconds=time.perf_counter()-t,
                    **{k:getattr(s,k) for k,_ in s._fields_},solution=[ACTION_NAMES[a] for a in path[:n.value]] if status==1 else None)
    def close(self):
        if self.ptr:self.api.close_tables(self.ptr);self.ptr=None
def prove(core,raw,ub,deadline,orders=b'',tt=65536,nodes=500000000,max_depth=34,rotations=False,emit=lambda event:None,prior_lower=None):
    if ub is not None:verify(raw,ub)
    roots=core.bounds(raw,rotations);root_in_time=time.perf_counter()<=deadline;lower=max(map(max,roots)) if root_in_time else 0;logs=[]
    info=dict(root_probes=roots,root_in_time=root_in_time,initial_incumbent=ub,tt_slots=tt,orders_hex=orders.hex(),native_sha256=core.binary_sha,
              pdb_sha256=HASHES,contours=logs)
    if hasattr(core,"perimeter"):info["perimeter"]=core.perimeter.copy()
    if prior_lower is not None:
        lower=max(lower,prior_lower);info["continued_lower"]=prior_lower
    if ub is not None and lower>len(ub):raise RuntimeError('inconsistent root bounds')
    while lower<=max_depth and (ub is None or lower<len(ub)):
        remaining=deadline-time.perf_counter()
        if remaining<=0 or (nodes is not None and nodes<=0):break
        row=core.search(raw,lower,remaining,nodes,tt,orders);logs.append(row)
        if nodes is not None:nodes-=row['nodes']
        if row['outcome']=='found':
            verify(raw,row['solution'])
        row['credited']=row['outcome']!='interrupted' and time.perf_counter()<=deadline
        if not row['credited']:
            emit(dict(type='contour',row=row,lower=lower,solution=ub))
            break
        if row['outcome']=='found':
            ub=row['solution']
            if len(ub)!=lower:raise RuntimeError('contradiction: shorter than proved lower bound')
        elif row['outcome']=='exhausted':lower+=1
        emit(dict(type='contour',row=row,lower=lower,solution=ub))
        if row['outcome']!='exhausted':break
    return dict(**info,lower=lower,upper=len(ub) if ub is not None else None,solution=ub,
                optimal=ub is not None and lower==len(ub))
