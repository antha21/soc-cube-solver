"""Independent breadth-first oracle, frame algebra, interrupt semantics and tamper tests."""
import copy
import json
import random
import tempfile
import time
from pathlib import Path
import numpy as np
from bidir import (Frontier, GOAL, apply_batch, inverse_matrix, orbit_keys, relative, search,
                   transform_word)
from check_certificate import check
from exact import BASE, prove
from perimeter import PerimeterCore, build
from states import ACTION_NAMES, SOCCube, decode, pack, verify, yaw

def test_v2(pdb):
    rng=random.Random(3070)
    distances={GOAL:0};layer=[GOAL]
    for depth in range(1,4):
        layer2=[]
        for state in layer:
            cube=decode(state)
            for a in range(18):
                child=pack(cube.copy().apply_moves([a]))
                if child not in distances:distances[child]=depth;layer2.append(child)
        layer=layer2
    with tempfile.TemporaryDirectory() as tmp:
        filename=build(tmp,2)
        core=PerimeterCore(pdb,tmp,2,8)
        assert core.distances(list(distances))==[d if d<=2 else -1 for d in distances.values()]
        for raw in rng.sample(layer,32):
            m=np.frombuffer(raw,np.uint8).reshape(1,41)
            assert relative(inverse_matrix(raw),m).tobytes()==GOAL
            key,frame=next(orbit_keys(m))
            for j in range(4):
                s=np.frombuffer(raw,np.uint8).reshape(1,41)
                k,f=next(orbit_keys(s));assert k==key
                sf=raw
                for i in range(f):sf=yaw(sf)
                v=np.frombuffer(sf,np.uint8)
                assert bytes(np.r_[3*v[:8]+v[8:16],2*v[16:28]+v[28:40],v[40]])==k
                first=apply_batch(s,np.zeros(18,dtype=int),np.arange(18))
                for a,c in enumerate(first):assert c.tobytes()==pack(decode(raw).apply_moves([a]))
                raw=yaw(raw)
            r=core.search(raw,2,10,100000,32);assert r['outcome']=='exhausted'
            # Bound three forces a parallel split outside B2.
            r=core.search(raw,3,10,100000,32);assert r['outcome']=='found';verify(raw,r['solution'])
            rr=core.search(raw,3,10,r['nodes'],32,caps=[b['nodes'] for b in r['branches']])
            assert rr['branches']==r['branches']
        sample=pack(SOCCube().apply_moves("R U F L2 D B U R2 L' F U".split()))
        p=prove(core,sample,None,time.perf_counter()+10,nodes=5)
        assert p['contours'][-1]['outcome']=='interrupted'
        check(core,dict(state=sample.hex(),proof=p))
        bad=copy.deepcopy(p);bad['contours'][-1]['branches'][0]['trace']^=1
        try:check(core,dict(state=sample.hex(),proof=bad))
        except ValueError:pass
        else:raise AssertionError('accepted altered branch')
        p=prove(core,GOAL,None,time.perf_counter()+4);assert p['solution']==[] and p['optimal']
        core.close()
        with filename.open('r+b') as out:out.write(b'X')
        try:PerimeterCore(pdb,tmp,2,1)
        except ValueError:pass
        else:raise AssertionError('accepted damaged table')
    def uniform(idx,deadline):return np.zeros(len(idx)),np.zeros((len(idx),18))
    raw=pack(SOCCube().apply_moves(['F','R','U']))
    paths=[];path,stats=search(raw,uniform,time.perf_counter()+10,256,3,lambda w,t:paths.append(w))
    assert len(path)==3 and stats['orbit_collisions'] and stats['yaw_roots']==[0,1,2,3]
    for path in paths:verify(raw,path)
    print('PASS: exact B2 membership across all 3,502 states of B3; native branch replay, timeout, tamper, yaw and beam joins.')

def test_cuda():
    import torch
    from neural import Guide
    from deepcube.model import load_checkpoint
    from deepcube.soc_env import slot_indices
    from frozen_cpu import FrozenCPU
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for --cuda-v2')
    checkpoint=BASE/'deepcube_soc_checkpoint.pt'
    cpu=FrozenCPU(checkpoint);model,_=load_checkpoint(checkpoint,torch.device('cuda'))
    guide=Guide(model,torch.device('cuda'),4096)
    m=np.stack([np.frombuffer(pack(SOCCube().apply_moves([a])),np.uint8) for a in range(18)])
    idx=slot_indices(m[:,:8],m[:,8:16],m[:,16:28],m[:,28:40],m[:,40].astype(int))
    a=cpu.evaluate(idx,time.perf_counter()+30);b=guide.evaluate_bidir(idx,time.perf_counter()+30)
    for left,right in zip(a,b):np.testing.assert_allclose(left,right,rtol=2e-3,atol=3e-3)
    raw=pack(SOCCube().apply_moves(['R','F','D']))
    word,_=search(raw,guide.evaluate_bidir,time.perf_counter()+15,256,3)
    if word is None or not verify(raw,word):raise ValueError('CUDA bidirectional replay')
    print('PASS: checkpoint CPU reference vs CUDA on 18 moves and real CUDA beam collision replay.')
