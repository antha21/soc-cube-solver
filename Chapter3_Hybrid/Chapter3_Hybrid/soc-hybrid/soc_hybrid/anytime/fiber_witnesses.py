"""Post-run mathematical certificates. This module is never imported by a solver worker."""
import argparse
import itertools
import json
from pathlib import Path
from states import ACTION_NAMES, AXES, SOCCube, pack, verify

def inverse(word):
    return [m if m.endswith('2') else m[0] if m.endswith("'") else m+"'" for m in reversed(word)]

def make_report(lines):
    fibers={};centers={}
    for text in lines:
        kind,*v=text.split()
        if kind=='fiber':fibers[int(v[0])]=list(map(int,v[1:]))
        elif kind=='center':
            k,n=map(int,v[:2]);w=v[2:];c=SOCCube();c.u_center=k
            if n<0:continue
            if len(w)!=n or not verify(pack(c),w):raise ValueError('center witness')
            centers[k]=w
        else:raise ValueError('unrecognized fiber report')
    if set(fibers)!=set(range(8)) or set(centers)!={1,2,3}:raise ValueError('expected complete B7 audit')
    ordinary_shells=[1,18,243,3240,43239,574908,7618438,100803036]
    soc_shells=[1,18,243,3240,43239,575024,7623818,100953138]
    for d,row in fibers.items():
        if sum(row)!=sum(ordinary_shells[:d+1]) or sum((i+1)*n for i,n in enumerate(row))!=sum(soc_shells[:d+1]):
            raise ValueError('fiber projection totals')
    # Find short lifts of every side-face generator. Conjugating a central
    # identity-cubie word by a cyclic shift preserves its marked-center action.
    records={}
    for a in ACTION_NAMES:
        if a[0] in 'UD':continue
        target=SOCCube().apply_moves([a])
        records[(a,0)]=[a]
    for word in centers.values():
        for axes in itertools.permutations(range(3)):
            for signs in itertools.product((-1,1),repeat=3):
                facemap={f:next(g for g,q in AXES.items() if q==tuple(v[j]*sg for j,sg in zip(axes,signs))) for f,v in AXES.items()}
                # Enumerating both exponent signs includes every proper rotation and reflection.
                for source in (word,inverse(word)):
                    w=[facemap[m[0]]+m[1:] for m in source]
                    z=SOCCube().apply_moves(w)
                    if pack(z)[:40]!=pack(SOCCube())[:40]:continue
                    for i,first in enumerate(w):
                        a=inverse([first])[0]
                        if a[0] in 'UD':continue
                        suffix=w[i+1:]+w[:i];key=(a,z.u_center)
                        if key not in records or len(suffix)<len(records[key]):records[key]=suffix
    rows=[]
    for a in ACTION_NAMES:
        if a[0] in 'UD':continue
        for k in range(4):
            w=records[(a,k)];target=SOCCube().apply_moves([a]);target.u_center=k
            verify(pack(target),inverse(w));rows.append(dict(action=a,center=k,word=w))
    M=max(len(r['word']) for r in rows)
    if M>13:raise ValueError('side-face lift length')
    return dict(fibers_by_radius=fibers,pure_center_solutions=centers,side_face_lifts=rows,
                longest_side_lift=M,diameter_upper=max(2+max(map(len,centers.values())),19+M))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('native_output',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    report=make_report(a.native_output.read_text(encoding='utf-8-sig').splitlines())
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: replayed pure corrections and all 48 side-face lifts. SOC diameter <=',report['diameter_upper'])
