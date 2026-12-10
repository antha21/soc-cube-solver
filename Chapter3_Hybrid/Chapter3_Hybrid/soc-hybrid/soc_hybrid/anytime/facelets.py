"""Canonical facelet order: U,D,L,R,F,B, row-major as seen from outside.

Geometry is shared by the local view and the Python bridge. All 54 stickers are
specified, including six fixed-color centers; only the U center has an arrow.
"""
import numpy as np
FACES = "UDLRFB"
AXES = dict(U=(0,1,0), D=(0,-1,0), L=(-1,0,0), R=(1,0,0), F=(0,0,1), B=(0,0,-1))
CORNERS = ["URF","UFL","ULB","UBR","DFR","DLF","DBL","DRB"]
EDGES = ["UR","UF","UL","UB","DR","DF","DL","DB","FR","FL","BL","BR"]

def face_index(face, pos):
    x,y,z = pos
    return {"F":(1-y)*3+x+1, "B":(1-y)*3+1-x,
            "R":(1-y)*3+1-z, "L":(1-y)*3+z+1,
            "U":(z+1)*3+x+1, "D":(1-z)*3+x+1}[face]

def facelets(state):
    s = np.asarray(state).reshape(41)
    out = [face for face in FACES for _ in range(9)]
    for names, perm, orient in [(CORNERS,s[:8],s[8:16]),(EDGES,s[16:28],s[28:40])]:
        for slot, faces in enumerate(names):
            pos = tuple(sum(AXES[f][i] for f in faces) for i in range(3))
            colors = names[int(perm[slot])]
            for k, face in enumerate(faces):
                out[FACES.index(face)*9+face_index(face,pos)] = colors[(k-int(orient[slot]))%len(faces)]
    return out

def parity(perm):
    return -1 if sum(int(perm[i]>perm[j]) for i in range(len(perm)) for j in range(i+1,len(perm)))%2 else 1

def visual_state(state):
    s = np.asarray(state).reshape(41)
    cp, ep = parity(s[:8]), parity(s[16:28])
    return dict(state=s.tolist(), facelets=facelets(s), face_order=FACES, omega_m=int(s[40]),
                parity=dict(corners=cp,edges=ep,product=cp*ep,valid=cp==ep),
                orientation_valid=bool(sum(s[8:16])%3==0 and sum(s[28:40])%2==0))
