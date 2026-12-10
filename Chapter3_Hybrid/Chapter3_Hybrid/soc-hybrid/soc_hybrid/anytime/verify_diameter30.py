"""Standalone positive-witness checker for the 30-turn SOC upper bound. Python stdlib only."""
import argparse
import gzip
import itertools
import json
from pathlib import Path

FACES='UDLRFB'
NORMAL=dict(U=(0,1,0),D=(0,-1,0),L=(-1,0,0),R=(1,0,0),F=(0,0,1),B=(0,0,-1))
MOVES=[f+s for f in FACES for s in ('','2',"'")]
HOME=bytes(range(54))
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def quarter(v,n):
    # Rodrigues' formula for +pi/2 around outward face normal n.
    c=(n[1]*v[2]-n[2]*v[1],n[2]*v[0]-n[0]*v[2],n[0]*v[1]-n[1]*v[0])
    return tuple(x+dot(n,v)*y for x,y in zip(c,n))
def moves():
    stickers=[(p,n) for n in NORMAL.values() for p in itertools.product((-1,0,1),repeat=3) if dot(p,n)==1]
    tables={}
    for f,n in NORMAL.items():
        dest=[stickers.index((quarter(p,n),quarter(v,n))) if dot(p,n)==1 else i for i,(p,v) in enumerate(stickers)]
        turn=bytes.maketrans(HOME,bytes(dest));p=HOME
        for m in (f,f+'2',f+"'"):
            p=p.translate(turn);tables[m]=bytes.maketrans(HOME,p)
    return tables
TABLE=moves()
def replay(word):
    p=HOME;k=0
    for m in word:
        p=p.translate(TABLE[m])
        if m[0]=='U':k=(k+{'':1,'2':2,"'":3}[m[1:]])%4
    return p,k
def axis(m):return FACES.index(m[0])//2
def admissible_triple(t):
    return t[0][0]!=t[1][0] and t[1][0]!=t[2][0] and len(set(map(axis,t)))>1
def require(condition,message):
    if not condition:raise ValueError(message)
def check(data):
    for k,limit in ((1,14),(2,10),(3,14)):
        w=data['pure_center_solutions'][str(k)]
        require(len(w)<=limit and replay(w)==(HOME,(-k)%4),'pure center correction')
    covered=set()
    for base,k,w in data['replacements']:
        require(len(base)==3 and k in (1,3) and len(w)<=13,'witness format')
        g,omega=replay(base)
        require(replay(w)==(g,(omega+k)%4),'invalid substitution')
        covered.add((*base,k))
    exceptional={1:0,3:0}
    for word in itertools.product(MOVES,repeat=4):
        if not admissible_triple(word[:3]) or not admissible_triple(word[1:]):continue
        for k in (1,3):
            if (*word[:3],k) in covered or (*word[1:],k) in covered:continue
            a,b,c,d=word
            require(a==c and b==d and a.endswith('2') and b.endswith('2') and axis(a)!=axis(b),'unhandled window')
            require(replay([a,b]*6)[0]==HOME,'exceptional alternating word')
            exceptional[k]+=1
    print(f'PASS: {len(covered)} distinct three-turn substitutions; exceptional windows {exceptional}; SOC HTM diameter <= 30 given ordinary HTM diameter 20.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('proof',nargs='?',type=Path,default=Path(__file__).parent/'validation'/'cover30.json.gz')
    with gzip.open(p.parse_args().proof,'rt',encoding='utf8') as f:check(json.load(f))
