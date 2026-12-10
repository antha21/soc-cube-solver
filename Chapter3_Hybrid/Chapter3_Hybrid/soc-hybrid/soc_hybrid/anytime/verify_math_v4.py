"""Independent positive witnesses and finite proper-rotation orbit of the ordinary Superflip."""
import itertools
import json
import numpy as np
from exact import BASE
from states import ACTION_NAMES,AXES,SOCCube,pack,verify
from v4_core import inverse_word
from verify_diameter30 import replay,HOME
from verify_fibers8 import main as check_full_fiber

def main():
    check_full_fiber()
    permutation,exponent=replay(['U','R']*105)
    if permutation!=HOME or exponent!=1:raise ValueError('kernel generator witness')
    word="U' R2 F' B' R' B2 R' U2 L' B2 R' U D R2 F' R L' B2 U2 F2".split()
    sf=SOCCube();sf.edge_flip[:]=1;ordinary=pack(sf)[:40]
    orbit=set();rotations=0
    for up,right in itertools.permutations(AXES,2):
        u,r=np.array(AXES[up]),np.array(AXES[right])
        if u@r:continue
        rot=np.stack([r,u,np.cross(r,u)],axis=1)
        face={f:next(g for g,t in AXES.items() if tuple(rot@v)==t) for f,v in AXES.items()};rotations+=1
        for w in (word,inverse_word(word)):
            relabeled=[face[m[0]]+m[1:] for m in w]
            state=pack(SOCCube().apply_moves(relabeled))
            if state[:40]!=ordinary:raise ValueError('ordinary rotation failed')
            verify(state,inverse_word(relabeled));orbit.add(state[-1])
    if rotations!=24 or orbit!={0,1,2,3}:raise ValueError('incomplete residue orbit')
    for k,v in json.loads((BASE/'results/superflip_certificates.json').read_text()).items():
        raw=ordinary+bytes([int(k)])
        if v['state']!=raw.hex() or len(v['solution'])!=20:raise ValueError('witness identity')
        verify(raw,v['solution'])
    print('PASS: pure-center generator, 24 proper rotations, four Superflip residues and four archived length-20 sticker/cubie replays.')
if __name__=='__main__':main()
