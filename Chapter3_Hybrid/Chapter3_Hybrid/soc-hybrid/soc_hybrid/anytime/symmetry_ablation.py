"""Isolated state-only upper-bound experiment; one process per case, no checkpoint or known word."""
import argparse,ctypes as C,json,subprocess,sys,time,os
from pathlib import Path
from exact import BASE,digest
from states import decode,verify,ACTION_NAMES
from orbit_upper import axis_normalize,transport
def solve(raw,seconds):
    start=time.perf_counter();deadline=start+seconds
    name='soc_contour_v3.dll' if os.name=='nt' else 'libsoc_contour_v3.so'
    dll=next(BASE/s/name for s in ('build-v3/Release','build-v3') if (BASE/s/name).exists())
    a=C.CDLL(str(dll));a.open_phase.restype=C.c_void_p;a.close_phase.argtypes=[C.c_void_p]
    a.phase_upper.argtypes=[C.c_void_p,C.c_char_p,C.c_int,C.c_double,C.c_void_p,C.POINTER(C.c_uint64)]
    table=a.open_phase()
    if not table:raise RuntimeError('phase tables unavailable')
    def phase(s,cut,end):
        decode(s);p=(C.c_uint8*65)();v=C.c_uint64()
        n=a.phase_upper(table,s,cut,max(0.,end-time.perf_counter()),p,C.byref(v))
        if n< -1:raise RuntimeError('phase search failed')
        if n<0:return None,v.value
        word=[ACTION_NAMES[k] for k in p[:n]];verify(s,word);return word,v.value
    events=[];best=None
    def emit(word,source):
        nonlocal best
        word=axis_normalize(word);verify(raw,word)
        if time.perf_counter()<=deadline and (best is None or len(word)<len(best)):
            best=word;events.append(dict(seconds=time.perf_counter()-start,source=source,length=len(word)))
    try:
        path,v=phase(raw,31,min(deadline,start+seconds*.26))
        if path is not None:emit(path,'two_phase')
        stats=transport(raw,phase,deadline-.1,emit,len(best) if best is not None else None)
        return dict(state=raw.hex(),solution=best,length=len(best) if best is not None else None,events=events,phase_visits=v,transport=stats,
                    search_seconds=time.perf_counter()-start,cap_seconds=seconds,native_sha256=digest(dll))
    finally:a.close_phase(table)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',action='store_true');p.add_argument('--seconds',type=float,default=12)
    p.add_argument('--out',type=Path);p.add_argument('--ids',nargs='+',default=['sf0','sf1','sf2','sf3']);a=p.parse_args()
    if a.worker:
        print(json.dumps(solve(bytes.fromhex(sys.stdin.read().strip()),a.seconds)));sys.exit()
    if a.out is None:p.error('--out required')
    a.out.mkdir(parents=True,exist_ok=False)
    for r in json.loads((BASE/'cases.json').read_text()):
        if r['id'] not in a.ids:continue
        t=time.perf_counter();cp=subprocess.run([sys.executable,__file__,'--worker','--seconds',str(a.seconds)],input=r['state'],text=True,capture_output=True,check=True)
        row=json.loads(cp.stdout);row.update(id=r['id'],process_seconds=time.perf_counter()-t)
        (a.out/(r['id']+'.json')).write_text(json.dumps(row,indent=2));print(r['id'],row['length'],flush=True)
