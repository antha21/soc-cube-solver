"""Offline constructive upper bound. The hybrid inference process has no dependency on this file."""
import argparse
import itertools
import json
from pathlib import Path
from fiber_witnesses import inverse
from states import ACTION_NAMES, AXES, SOCCube, pack, verify

def axis(a):return 'UDLRFB'.index(a[0])//2
def transforms():
    for sx,sz,swap in itertools.product((1,-1),(1,-1),(False,True)):
        det=sx*sz*(-1 if swap else 1)
        tr={}
        for face,(x,y,z) in AXES.items():
            normal=(sz*z,y,sx*x) if swap else (sx*x,y,sz*z)
            tr[face]=next(g for g,v in AXES.items() if v==normal)
        yield tr,det

def mapped(word,tr,det):
    return [tr[m[0]]+(inverse([m])[0] if det<0 else m)[1:] for m in word]

def target(pair,offset):
    c=SOCCube().apply_moves(pair);c.u_center=(c.u_center+offset)%4;return pack(c)

def extend(cover,pair,k,word):
    for tr,det in transforms():
        base=mapped(pair,tr,det);lift=mapped(word,tr,det)
        for reverse in (False,True):
            g=inverse(base) if reverse else base
            w=inverse(lift) if reverse else lift
            off=(k*det*(-1 if reverse else 1))%4
            verify(target(g,off),inverse(w))
            cover[(*g,off)]=w

def check(seeds,center_words):
    cover={}
    for r in seeds:
        extend(cover,r['pair'],r['offset'],r['word'])
    for a,b in itertools.product(ACTION_NAMES,repeat=2):
        if axis(a)==axis(b):continue
        for k in range(4):
            if k%2==0:cover[a,b,k]=[a,b]+(center_words['2'] if k==2 else [])
            w=cover[a,b,k];verify(target([a,b],k),inverse(w))
            if len(w)>13:raise ValueError('pair lift exceeds 13')
    if len(cover)!=864:raise ValueError('incomplete transverse pair coverage')
    for k in (1,2,3):verify(target([],k),center_words[str(k)])
    short=2+max(map(len,center_words.values()))
    max_lift=max(map(len,cover.values()))
    return dict(covered=len(cover),longest_lift=max_lift,diameter_upper=max(short,20-2+max_lift))

def regenerate(args):
    from perimeter import PerimeterCore
    core=PerimeterCore(args.pdb,args.ball_dir,7,1);seeds=[];cover={}
    for a,b,k in itertools.product(ACTION_NAMES,ACTION_NAMES,(1,3)):
        if axis(a)==axis(b) or (a,b,k) in cover:continue
        row=core.search(target([a,b],k),13,86400,100000000,4096)
        if row['outcome']!='found':raise ValueError('could not reconstruct lift')
        w=inverse(row['solution']);extend(cover,[a,b],k,w)
        seeds.append(dict(pair=[a,b],offset=k,word=w))
    core.close();return seeds

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--witnesses',type=Path,default=Path('validation/pair_seeds.json'))
    p.add_argument('--centers',type=Path,default=Path('validation/fibers.json'))
    p.add_argument('--regenerate',action='store_true');p.add_argument('--pdb',default='pdb-v2');p.add_argument('--ball-dir',default='balls')
    args=p.parse_args()
    seeds=regenerate(args) if args.regenerate else json.loads(args.witnesses.read_text())
    centers=json.loads(args.centers.read_text())['pure_center_solutions']
    print(json.dumps(check(seeds,centers)))
    if args.regenerate:args.witnesses.write_text(json.dumps(seeds,indent=2)+'\n')
