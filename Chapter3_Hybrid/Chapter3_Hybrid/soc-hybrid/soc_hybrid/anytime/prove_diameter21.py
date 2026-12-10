"""A direct bounded decision test on four lifts of each selected ordinary state."""
import argparse, hashlib, itertools, json, platform, sys, time
import psutil
from pathlib import Path
from exact import BASE,HASHES,digest
from projection_probe import targets
from states import decode,verify,stickers
from deepcube.geometry import identity
from v3_core import V3Core

def cube_symmetries(raw):
    home=identity();perm=dict(zip(home,stickers(raw)));count=0
    for p in itertools.permutations(range(3)):
        sign=(-1)**sum(p[i]>p[j] for i in range(3) for j in range(i+1,3))
        for a,b,c in itertools.product((-1,1),repeat=3):
            if a*b*c!=sign:continue
            def rot(v):return tuple(s*v[k] for s,k in zip((a,b,c),p))
            def image(st):return tuple(rot(x) for x in st)
            if all(perm[image(x)]==image(y) for x,y in perm.items()):count+=1
    return count

def canonical(record):
    return hashlib.sha256(json.dumps(record,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def check_record(core,row,second=False):
    if row['sha256']!=canonical({k:v for k,v in row.items() if k!='sha256'}):raise ValueError('record digest')
    if row['tables']!=HASHES or any(row['perimeter'].get(k)!=core.perimeter[k] for k in ('format','radius','sha256','boundary_sha256','tt_mib')):raise ValueError('table identity')
    raw=bytes.fromhex(row['state']);decode(raw);b=row['contour']
    if b['bound']!=20:raise ValueError('wrong decision threshold')
    if b['outcome']=='found':verify(raw,b['solution'])
    if row['claim_lower_21']!=(b['outcome']=='exhausted'):raise ValueError('outcome mismatch')
    q=core.search(raw,20,1e8,caps=[j['nodes'] for j in b['branches']])
    if (q['branches'],q['outcome'],q['solution'])!=(b['branches'],b['outcome'],b['solution']):raise ValueError('decision replay')
    if second and b['outcome']=='exhausted':
        # A structurally separate serial traversal uses PDBs only.
        from exact import Core
        ref=Core(core.pdb_directory)
        try:other=ref.search(raw,20,1e8,2**64-1,0,b'')
        finally:ref.close()
        if other['outcome']!='exhausted':raise ValueError('independent decision')
    return True

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--check',type=Path,nargs='+');p.add_argument('--second-traversal',action='store_true')
    p.add_argument('--pdb',default=BASE/'pdb-v2');p.add_argument('--ball-dir',default=BASE/'balls');p.add_argument('--boundary-dir',default=BASE/'boundary-cache')
    p.add_argument('--seconds',type=float,default=60.);p.add_argument('--public',type=int,choices=range(1,11),default=2);p.add_argument('--extra',type=int,default=1);p.add_argument('--threads',type=int,default=8)
    p.add_argument('--tt-mib',type=int,default=512);a=p.parse_args()
    if a.seconds<=0 or a.extra<0 or not (a.out or a.check):p.error('select --out or --check, positive seconds')
    core=V3Core(a.pdb,a.ball_dir,7,a.threads,a.boundary_dir,a.tt_mib)
    try:
        if a.check:
            for path in a.check:check_record(core,json.loads(path.read_text()),a.second_traversal);print('verified',path)
            return
        a.out.mkdir(parents=True,exist_ok=False)
        catalog=json.loads((BASE/'validation/v3/public20.json').read_text());ranked=[]
        for pos in catalog['positions']:
            raw=bytes.fromhex(pos['cubies'])
            if cube_symmetries(raw+bytes(1))!=1:continue
            score=max(max(map(max,core.bounds(raw+bytes([k]),True))) for k in range(4))
            ranked.append((score,pos['id'],raw))
        pick=[(name,raw,True) for _,name,raw in sorted(ranked,reverse=True)[:a.public]]
        if not pick:raise ValueError('no asymmetric distance-20 bases')
        first_count=len(pick)
        ranking=[]
        if a.extra:
            for item in json.loads((BASE/'deep_candidates.json').read_text()):
                base=bytes.fromhex(item['state'])[:40]
                if cube_symmetries(base+b'\0')!=1:continue
                score=max(max(map(max,core.bounds(base+bytes([k]),True))) for k in range(4))
                ranking.append((score,item['id'],base))
            used={x[1] for x in pick}
            for score,name,base in sorted(ranking,reverse=True):
                if base in used:continue
                pick.append((name,base,False));used.add(base)
                if len(pick)==a.extra+first_count:break
        for name,base,known in pick:
            for k in range(4):
                raw=base+bytes([k]);b=core.search(raw,20,a.seconds)
                row=dict(candidate=name,state=raw.hex(),u=k,ordinary_distance20_source=catalog['source'] if known else None,
                    proper_rotation_stabilizer_order=cube_symmetries(raw),tables=HASHES,perimeter=core.perimeter,native_sha256=core.binary_sha,
                    host=platform.platform(),seconds_cap=a.seconds,contour=b,claim_lower_21=b['outcome']=='exhausted')
                mem=psutil.Process().memory_info()
                if hasattr(mem,'peak_wset'):rss=mem.peak_wset
                else:
                    import resource
                    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
                row.update(peak_rss_bytes=int(rss),peak_cuda_allocated_bytes=0,peak_cuda_reserved_bytes=0)
                row['sha256']=canonical(row);(a.out/f'{name}_{k}.json').write_text(json.dumps(row,indent=2))
                print(name,k,b['outcome'],b['nodes'],flush=True)
    finally:core.close()
if __name__=='__main__':main()
