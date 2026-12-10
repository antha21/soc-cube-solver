"""Regression cases for the radius+1 boundary, prefix replay and proposed V3 joins."""
import copy,json,random,tempfile,time
from pathlib import Path
import numpy as np
from bidir import GOAL,search
from exact import BASE,prove
from check_certificate import check
from states import ACTION_NAMES,SOCCube,pack,decode,verify
from v3_core import V3Core,boundary,build

def test(pdb,cuda=False):
    with tempfile.TemporaryDirectory() as folder:
        d=Path(folder);build(d,2);f=boundary(d,3);c=V3Core(pdb,d,2,4,d,1)
        rings=[[GOAL]];known={GOAL}
        for _ in range(4):
            following=[]
            for state in rings[-1]:
                cube=decode(state)
                for m in range(18):
                    nxt=pack(cube.copy().apply_moves([m]))
                    if nxt not in known:known.add(nxt);following.append(nxt)
            rings.append(following)
        rng=random.Random(17)
        for depth,ring in enumerate(rings):
            samples=rng.sample(ring,min(12,len(ring)))
            for raw in samples:
                mat=np.frombuffer(raw,np.uint8).reshape(1,41);ds,paths=c.suffixes(mat)
                assert int(ds[0])==(depth if depth<=2 else -1)
                if ds[0]>=0:verify(raw,[ACTION_NAMES[a] for a in paths[0,:ds[0]]])
                r=c.search(raw,depth,30);assert r['outcome']=='found' and len(r['solution'])==depth
                if depth:
                    exc=c.search(raw,depth-1,30);assert exc['outcome']=='exhausted'
                caps=[b['nodes'] for b in r['branches']]
                c.threads=1;replay=c.search(raw,depth,30,caps=caps);c.threads=4
                assert replay['branches']==r['branches']
        raw=rings[4][-1];row=prove(c,raw,None,time.perf_counter()+10,nodes=None,rotations=True)
        check(c,dict(state=raw.hex(),proof=row))
        bad=copy.deepcopy(row);bad['perimeter']['boundary_sha256']='wrong'
        try:check(c,dict(state=raw.hex(),proof=bad))
        except ValueError:pass
        else:raise AssertionError('accepted changed filter pin')
        zero=c.search(raw,8,0);assert zero['outcome']=='interrupted'
        assert c.search(raw,8,10,caps=[i['nodes'] for i in zero['branches']])['branches']==zero['branches']
        def uniform(idx,end):return np.zeros(len(idx)),np.zeros((len(idx),18))
        if cuda:
            import torch
            from deepcube.model import load_checkpoint
            from neural import Guide
            if not torch.cuda.is_available():raise RuntimeError('expected CUDA')
            model,_=load_checkpoint(BASE/'deepcube_soc_checkpoint.pt',torch.device('cuda'))
            guide=Guide(model,torch.device('cuda'),8192)
            def evaluate(idx,end):
                with torch.autocast(device_type='cuda',dtype=torch.float16):
                    v,p=guide.evaluate_bidir(idx,end)
                    if not np.isfinite(v).all() or not np.isfinite(p).all():raise ValueError('non-finite model output')
                    return v,p
        else:evaluate=uniform
        sources=[];path,stats=search(rings[3][97],evaluate,time.perf_counter()+12,256,3,
            lambda w,src:sources.append(src),join=c.suffixes,back_depth=2)
        assert len(path)==3 and stats['ball_hits'] and 'forward_ball_join' in sources
        sol,_=c.phase_path(raw,25,time.perf_counter()+3)
        assert sol is not None and verify(raw,sol)
        c.close()
        with f.open('r+b') as handle:handle.write(b'BAD')
        try:V3Core(pdb,d,2,1,d,1)
        except ValueError:pass
        else:raise AssertionError('accepted changed boundary file')
    from verify_fibers8 import main
    main()
    print('PASS: V3 BFS oracle, exact suffixes, safe boundary, cross-thread prefix replay, filter tamper, timeout, beam join and two-phase replay.')
