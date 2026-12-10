"""Transport candidate paths among lifts using stabilizers of the unmarked sticker state."""
import itertools,time
from states import AXES,stickers,verify
from deepcube.geometry import identity
FACES='UDLRFB'
SUFFIX=('','','2',"'")
def axis_normalize(word):
    # Opposite faces commute. Combine maximal same-axis blocks, including
    # newly adjacent blocks exposed by cancellations.
    stack=[]
    for m in word:
        face=FACES.index(m[0]);axis=face//2
        if not stack or stack[-1][0]!=axis:stack.append([axis,0,0])
        block=stack[-1];j=1+face%2
        block[j]=(block[j]+{'':1,'2':2,"'":3}[m[1:]])%4
        if not block[1] and not block[2]:stack.pop()
    return [FACES[2*a+j]+SUFFIX[n] for a,x,y in stack for j,n in enumerate((x,y)) if n]
def stabilizers(raw):
    perm=dict(zip(identity(),stickers(raw)));output=[]
    for p in itertools.permutations(range(3)):
        sign=(-1)**sum(p[i]>p[j] for i in range(3) for j in range(i+1,3))
        for a,b,c in itertools.product((-1,1),repeat=3):
            if a*b*c!=sign:continue
            def rot(v):return tuple(s*v[k] for s,k in zip((a,b,c),p))
            def image(st):return tuple(rot(x) for x in st)
            if all(perm[image(x)]==image(y) for x,y in perm.items()):
                output.append({f:next(g for g,w in AXES.items() if w==rot(v)) for f,v in AXES.items()})
    return output

def transport(raw,phase,deadline,emit,upper=None):
    frames=[f for f in stabilizers(raw) if f['U']!='U']
    stats=dict(transport_frames=len(frames),attempted_lifts=0,phase_visits=0)
    if not frames:return stats
    for i in range(1,4):
        now=time.perf_counter()
        if now>=deadline:break
        source=raw[:40]+bytes([(raw[40]+i)%4]);stats['attempted_lifts']+=1
        path,visits=phase(source,min(30,upper+2) if upper is not None else 30,now+(deadline-now)/(4-i))
        stats['phase_visits']+=visits
        if path is None:continue
        for frame in frames:
            candidate=axis_normalize([frame[m[0]]+m[1:] for m in path])
            delta=sum({'':1,'2':2,"'":3}[m[1:]] for m in candidate if m[0]=='U')
            if (delta+raw[40])%4 or (upper is not None and len(candidate)>=upper):continue
            verify(raw,candidate);emit(candidate,'stabilizer_lift_transport');upper=len(candidate)
    return stats
