"""Beam frontiers in physical coordinates; backward logits are goal-conditioned by left translation."""
import time
import numpy as np
from deepcube.soc_env import (ACTION_NAMES, CENTER_DELTA, CORNER_PERM, CORNER_TWIST,
                              EDGE_PERM, EDGE_FLIP, SOCCube, slot_indices)
from states import AXES, CORNERS, EDGES, decode, pack, rotate, verify, yaw

GOAL=pack(SOCCube())
FACE_YAW={f:next(g for g,w in AXES.items() if w==rotate(v,1,1)) for f,v in AXES.items()}
TURN=np.array([ACTION_NAMES.index(FACE_YAW[m[0]]+m[1:]) for m in ACTION_NAMES],dtype=np.uint8)
FRAME=[np.arange(18,dtype=np.uint8)]
for _ in range(3):FRAME.append(TURN[FRAME[-1]])
FRAME=[bytes(a) for a in FRAME]
INVERT=bytes(3*(i//3)+2-i%3 for i in range(18))

def transform_word(word,power):
    table=FRAME[power%4]
    return bytes(table[a] for a in word)

def inverse_matrix(raw):
    s=np.frombuffer(raw,np.uint8);ci=np.argsort(s[:8]);ei=np.argsort(s[16:28])
    return np.r_[ci,(-s[8:16][ci].astype(int))%3,ei,s[28:40][ei],(-int(s[40]))%4].astype(np.uint8)

def relative(left,m):
    """Group product left*m, with the same slot-pullback convention as env-v2."""
    c=m[:,:8];e=m[:,16:28]
    return np.column_stack((left[c],(left[8+c]+m[:,8:16])%3,left[16+e],
                            left[28+e]^m[:,28:40],(left[40]+m[:,40])%4)).astype(np.uint8)

def yaw_table():
    # Compact cubie+orientation bytes, keyed by the destination slot.
    perm=[];lut=[]
    for names in (CORNERS,EDGES):
        offset=len(perm);n=len(names[0]);mapped=[''.join(FACE_YAW[c] for c in p) for p in names]
        dest=[next(i for i,m in enumerate(names) if set(m)==set(p)) for p in mapped]
        shift=[names[i].index(p[0]) for i,p in zip(dest,mapped)]
        for new_slot in range(len(names)):
            old_slot=dest.index(new_slot);perm.append(offset+old_slot)
            lut.append([dest[p]*n+(o+shift[old_slot]-shift[p])%n for p in range(len(names)) for o in range(n)])
    return np.array(perm), np.asarray(lut,dtype=np.uint8)

PERM,LUT=yaw_table()
def orbit_keys(m):
    k=np.column_stack((3*m[:,:8]+m[:,8:16],2*m[:,16:28]+m[:,28:40],m[:,40])).astype(np.uint8)
    orbit=[]
    for j in range(4):
        orbit.append(np.ascontiguousarray(k).view('V21').ravel().tolist())
        if j!=3:k=np.column_stack((LUT[np.arange(20),k[:,PERM]],k[:,20]))
    for item in zip(*orbit):
        best=min(item)
        yield best,item.index(best)

def apply_batch(m,parent,act):
    ci=CORNER_PERM[act];ei=EDGE_PERM[act];p=parent[:,None]
    return np.column_stack((m[p,ci],(m[p,8+ci]+CORNER_TWIST[act])%3,m[p,16+ei],
                            (m[p,28+ei]+EDGE_FLIP[act])%2,(m[parent,40]+CENTER_DELTA[act])%4)).astype(np.uint8)

class Frontier:
    def __init__(self,raw):
        self.m=np.frombuffer(raw,np.uint8).reshape(1,41)
        self.words=[b''];self.seen={raw}
    def step(self,evaluate,width,deadline,left):
        m=self.m if left is None else relative(left,self.m)
        values,logp=evaluate(slot_indices(m[:,:8],m[:,8:16],m[:,16:28],m[:,28:40],m[:,40].astype(int)),deadline)
        score=values[:,None]+0.3*logp
        if self.words[0]:
            face=np.fromiter((w[-1]//3 for w in self.words),int)
            score.reshape(-1,6,3)[np.arange(len(face)),face,:]=-np.inf
        # Stable ordering, accumulating enough exact, unseen children to fill the beam.
        order=np.argsort(-score.ravel(),kind='stable')
        words=[];blocks=[]
        for begin in range(0,len(order),width):
            if time.perf_counter()>=deadline:raise TimeoutError
            ix=order[begin:begin+width];ix=ix[np.isfinite(score.ravel()[ix])]
            if not len(ix):break
            par=ix//18;act=ix%18;children=apply_batch(self.m,par,act);keep=[]
            for j,key in enumerate(children.view('V41').ravel().tolist()):
                if key in self.seen:continue
                self.seen.add(key);keep.append(j);words.append(self.words[par[j]]+bytes((act[j],)))
                if len(words)==width:break
            if keep:blocks.append(children[keep])
            if len(words)==width:break
        if not words:return False
        self.words=words;self.m=np.concatenate(blocks);return True

def search(raw,evaluate,deadline,width=16384,depth=14,on_path=lambda p,source:None,initial=None,*,join=None,back_depth=None,improvements_only=False):
    """Perfect orbit keys join retained frontiers across all depths, directions and yaws."""
    decode(raw)
    best=list(initial) if initial is not None else None
    if best is not None:verify(raw,best)
    maps=[{},{}];stats={'beam_width':width,'max_depth':depth,'plies':[],'orbit_collisions':0,'yaw_roots':[]}
    stats.update(ball_probes=0,ball_hits=0,ball_plies=[])
    def register(side,front,frame):
        nonlocal best
        for i,((key,k),w) in enumerate(zip(orbit_keys(front.m),front.words)):
            if i%512==0 and time.perf_counter()>=deadline:raise TimeoutError
            prev=maps[side].get(key)
            current=(w,k,frame)
            if prev is None or len(w)<len(prev[0]):maps[side][key]=current
            other=maps[1-side].get(key)
            if other is None:continue
            stats['orbit_collisions']+=1
            f,b=(current,other) if side==0 else (other,current)
            if (join is not None or improvements_only) and best is not None and len(f[0])+len(b[0])>=len(best):continue
            suffix=transform_word(bytes(INVERT[a] for a in reversed(b[0])),b[1]-f[1])
            word=transform_word(f[0]+suffix,-f[2])
            path=[ACTION_NAMES[a] for a in word];verify(raw,path)
            if time.perf_counter()>=deadline:raise TimeoutError
            if best is None or len(path)<len(best):best=path;on_path(path,'bidirectional')
    roots=[];s=raw
    for j in range(4):
        if s not in [v for _,v in roots]:roots.append((j,s))
        s=yaw(s)
    stats['yaw_roots']=[j for j,_ in roots]
    # A separate allowance per distinct root avoids spending the full cap in the first frame.
    for index,(frame,root) in enumerate(roots):
        now=time.perf_counter();limit=now+(deadline-now)/(len(roots)-index)
        f,b=Frontier(root),Frontier(GOAL);left=inverse_matrix(root)
        try:
            register(0,f,frame);register(1,b,frame)
            for ply in range(1,depth+1):
                for side,front in enumerate((f,b)):
                    if side and back_depth is not None and ply>back_depth:continue
                    if time.perf_counter()>=limit:raise TimeoutError
                    if not front.step(evaluate,width,limit,left if side else None):raise TimeoutError
                    if side==0 and join is not None and ply<=16:
                        ds,suffixes=join(front.m)
                        hits=np.flatnonzero(ds>=0)
                        stats['ball_probes']+=len(ds);stats['ball_hits']+=len(hits)
                        stats['ball_plies'].append([frame,ply,len(ds),len(hits)])
                        for i in hits[np.argsort(ds[hits],kind='stable')]:
                            d=int(ds[i])
                            if best is not None and ply+d>=len(best):break
                            word=transform_word(front.words[i]+suffixes[i,:d].tobytes(),-frame)
                            candidate=[ACTION_NAMES[a] for a in word];verify(raw,candidate)
                            if time.perf_counter()>=deadline:raise TimeoutError
                            best=candidate;on_path(candidate,'forward_ball_join')
                    register(side,front,frame)
                    stats['plies'].append([frame,side,ply,len(front.words)])
        except TimeoutError:pass
    stats['retained_orbits']=[len(m) for m in maps]
    return best,stats
