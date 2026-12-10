"""Finite positive-witness proof for the SOC diameter. Never imported during inference."""
import argparse
import itertools
import json
from pathlib import Path
from pair_cover import axis, transforms, mapped, target
from fiber_witnesses import inverse
from states import ACTION_NAMES,verify

def commuted(word):
    blocks=[sorted(set(itertools.permutations(g))) for _,g in itertools.groupby(word,key=axis)]
    for groups in itertools.product(*blocks):yield sum(groups,())

def insert_orbit(covered,w,k,created,limit):
    if len(created)>limit:raise ValueError('oversize replacement')
    for tr,det in transforms():
        base=mapped(w,tr,det);v=mapped(created,tr,det)
        for inv in (False,True):
            b=inverse(base) if inv else base;path=inverse(v) if inv else v
            off=(k*det*(-1 if inv else 1))%4
            for word in commuted(b):
                key=(*word,off)
                if key not in covered:
                    verify(target(word,off),inverse(path))
                    covered[key]=path

def possible(w):
    # A shortest ordinary word has no same-face neighbors. Three consecutive
    # letters on a single axis commute and collapse to at most two letters.
    return all(x[0]!=y[0] for x,y in zip(w,w[1:])) and len(set(map(axis,w)))>1

def check(seeds,centers,export=None):
    for k in (1,2,3):
        w=centers[str(k)];verify(target([],k),w)
        if len(w)>(10 if k==2 else 14):raise ValueError('center witness length')
    pairs={};triples={}
    for r in seeds['pairs']:insert_orbit(pairs,r['base'],r['offset'],r['created'],12)
    for r in seeds['triples']:insert_orbit(triples,r['base'],r['offset'],r['created'],13)
    for w in itertools.product(ACTION_NAMES,repeat=3):
        if not possible(w):continue
        for k in (1,3):
            key=(*w,k)
            if key in triples:continue
            for v in commuted(w):
                if (*v[:2],k) in pairs:path=pairs[(*v[:2],k)]+[v[2]]
                elif (*v[1:],k) in pairs:path=[v[0]]+pairs[(*v[1:],k)]
                else:continue
                if len(path)>13:raise ValueError('triple length')
                verify(target(w,k),inverse(path));triples[key]=path;break
    exceptions={1:0,3:0}
    for w in itertools.product(ACTION_NAMES,repeat=4):
        if not possible(w[:3]) or not possible(w[1:]):continue
        for k in (1,3):
            if (*w[:3],k) in triples or (*w[1:],k) in triples:continue
            a,b,c,d=w
            if not (a==c and b==d and a.endswith('2') and b.endswith('2') and axis(a)!=axis(b)):
                raise ValueError(f'uncovered four-letter window {w}, offset {k}')
            # If every overlapping window is exceptional, the whole word is
            # alternating in this pair of involutions. (ab)^6=e bounds its length.
            verify(target([],0),[a,b]*6)
            exceptions[k]+=1
    if export:
        import gzip
        payload=dict(pure_center_solutions=centers,replacements=[[list(key[:3]),key[3],value] for key,value in sorted(triples.items())])
        export.write_bytes(gzip.compress(json.dumps(payload,separators=(',',':')).encode(),mtime=0))
    return dict(pair_witness_orbits=len(seeds['pairs']),triple_witness_orbits=len(seeds['triples']),
                covered_odd_triples=len(triples),exceptional_four_letter_windows=exceptions,
                max_checked_replacement=13,ordinary_diameter=20,diameter_upper=30)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--witnesses',type=Path,default=Path('validation/triple_seeds.json'))
    p.add_argument('--centers',type=Path,default=Path('validation/fibers.json'));p.add_argument('--export',type=Path);a=p.parse_args()
    print(json.dumps(check(json.loads(a.witnesses.read_text()),json.loads(a.centers.read_text())['pure_center_solutions'],a.export)))
