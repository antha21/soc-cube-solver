"""Offline preparation. Worker requests contain only a validated 41-byte state."""
import itertools,json,random
from pathlib import Path
from states import *
BASE=Path(__file__).resolve().parent
def save(p,data):p.write_text(json.dumps(data,indent=2)+'\n')
def inverse(word):
    return [m[0]+{'':"'","'":'','2':'2'}[m[1:]] for m in reversed(word)]
def prepare():
    paired=json.loads((BASE/'evidence/chapter2_paired.cases.json').read_text())
    rows=[dict(id=r['case_id'],k=r['k'],state=pack(SOCCube().apply_moves(r['scramble'].split())).hex()) for r in paired]
    unique={}
    witness="U' R2 F' B' R' B2 R' U2 L' B2 R' U D R2 F' R L' B2 U2 F2".split()
    # Superflip is invariant under all 24 ordinary rotations. A relabeling
    # need not preserve the marked face: identify and verify each resulting lift.
    for up,right in itertools.permutations(AXES,2):
        u=np.array(AXES[up]); r=np.array(AXES[right])
        if np.dot(u,r):continue
        M=np.stack([r,u,np.cross(r,u)],axis=1)
        mapped={f:next(face for face,v in AXES.items() if tuple(M@axis)==v) for f,axis in AXES.items()}
        for word in (witness,inverse(witness)):
            w=[mapped[m[0]]+m[1:] for m in word];raw=pack(SOCCube().apply_moves(w))
            sf=SOCCube();sf.edge_flip[:]=1;sf.u_center=raw[-1]
            assert pack(sf)==raw and len(w)==20
            verify(raw,inverse(w)); unique.setdefault(raw[-1],dict(state=raw.hex(),solution=inverse(w)))
    assert set(unique)=={0,1,2,3}
    save(BASE/'results/superflip_certificates.json',unique)
    rows.extend(dict(id=f'sf{omega}',state=unique[omega]['state']) for omega in range(4))
    save(BASE/'cases.json',rows)
    rng=random.Random(20261119)
    candidates=[]
    for k in range(22,27):
        for i in range(40):
            w=[]
            while len(w)<k:
                a=rng.choice(ACTION_NAMES)
                if w and a[0]==w[-1][0]:continue
                if i%2:
                    b=rng.choice([b for b in ACTION_NAMES if 'UDLRFB'.index(a[0])//2!='UDLRFB'.index(b[0])//2])
                    w.extend([a,b,*inverse([a]),*inverse([b])])
                else:w.append(a)
            w=w[:k]; candidates.append(dict(id=f'deep_{k}_{i:02}',k=k,kind='commutator' if i%2 else 'walk',state=pack(SOCCube().apply_moves(w)).hex(),construction=w))
    save(BASE/'deep_candidates.json',candidates)
if __name__=='__main__':prepare()
