"""Lossless state input and a sticker verifier independent of cubie moves."""
import numpy as np
from deepcube.soc_env import SOCCube, ACTION_NAMES
from deepcube.geometry import identity, FACES, rotate
from facelets import CORNERS, EDGES, AXES, parity

def pack(cube):
    return b''.join(np.asarray(a,dtype=np.uint8).tobytes() for a in cube.arrays())

def decode(raw):
    if len(raw)!=41: raise ValueError("expected 41 bytes")
    s=np.frombuffer(raw,np.uint8)
    if (sorted(s[:8])!=list(range(8)) or sorted(s[16:28])!=list(range(12))
        or max(s[8:16])>2 or int(sum(map(int,s[8:16])))%3 or max(s[28:40])>1
        or int(sum(map(int,s[28:40])))%2 or s[40]>3 or parity(s[:8])!=parity(s[16:28])):
        raise ValueError("unreachable SOC input")
    return SOCCube.from_arrays(s[:8],s[8:16],s[16:28],s[28:40],s[40])

def position(name):
    return tuple(sum(AXES[c][i] for c in name) for i in range(3))

def stickers(raw):
    c=decode(raw)
    result={s:s for s in identity()}
    for names,perm,orient in [(CORNERS,c.corners,c.corner_twist),(EDGES,c.edges,c.edge_flip)]:
        for i,slot in enumerate(names):
            piece=names[perm[i]]
            for k,face in enumerate(piece):
                result[(position(piece),AXES[face])]=(position(slot),AXES[slot[(k+orient[i])%len(slot)]])
    return [result[s] for s in identity()]

def verify(raw,moves):
    c=decode(raw)
    arr=stickers(raw)
    omega=int(c.u_center)
    for m in moves:
        if m not in ACTION_NAMES: raise ValueError(m)
        turns={"":1,"2":2,"'":3}[m[1:]]
        axis,sign=FACES[m[0]]
        if m[0]=='U': omega=(omega+turns)%4
        for _ in range(turns):
            arr=[(rotate(p,axis,sign),rotate(n,axis,sign)) if p[axis]==sign else (p,n) for p,n in arr]
    if arr!=identity() or omega or not c.apply_moves(moves).is_solved():
        raise ValueError("incumbent failed independent replay")
    return True

def yaw(raw):
    """Conjugate by a 90-degree rotation around +U. Marked U remains fixed."""
    rot=lambda v:rotate(v,1,1)
    home=identity(); lookup={s:i for i,s in enumerate(home)}
    transformed={tuple(map(rot,origin)):tuple(map(rot,dest)) for origin,dest in zip(home,stickers(raw))}
    cube=SOCCube();cube.u_center=raw[40]
    for names,perm,orient in [(CORNERS,cube.corners,cube.corner_twist),(EDGES,cube.edges,cube.edge_flip)]:
        slots={position(n):i for i,n in enumerate(names)}
        for j,piece in enumerate(names):
            dest,normal=transformed[(position(piece),AXES[piece[0]])]
            i=slots[dest];perm[i]=j
            orient[i]=next(k for k,f in enumerate(names[i]) if AXES[f]==normal)
    return pack(cube)
