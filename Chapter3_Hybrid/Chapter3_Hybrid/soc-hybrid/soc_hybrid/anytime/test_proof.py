"""Independent Python cubie BFS oracle and negative tests for proof acceptance."""
import argparse,json,random,time,copy
from exact import *
from states import *
from check_certificate import check
from deepcube.soc_env import expand_children
def test(pdb):
    q=Core(pdb);rng=random.Random(41);start=pack(SOCCube());ball={start:[]};frontier=[start]
    for d in range(3):
        nextlayer=[]
        for raw in frontier:
            c=decode(raw)
            for a,m in enumerate(ACTION_NAMES):
                r=pack(c.copy().apply_moves([m]))
                if r in ball:continue
                ball[r]=[ACTION_NAMES[3*(a//3)+2-a%3]]+ball[raw];nextlayer.append(r)
        frontier=nextlayer
    for raw,word in ball.items():verify(raw,word)
    for r in rng.sample(list(ball),8):
        turned=yaw(r)
        assert yaw(yaw(yaw(turned)))==r
        for m in ACTION_NAMES:
            axis=rotate(AXES[m[0]],1,1)
            equiv=next(f for f,v in AXES.items() if v==axis)+m[1:]
            assert yaw(pack(decode(r).apply_moves([m])))==pack(decode(turned).apply_moves([equiv]))
    for r in rng.sample(list(ball),48):
        lbs=q.bounds(r,True)
        assert max(map(max,lbs))<=len(ball[r])
        orders=bytes(rng.sample(range(18),18))
        for tt in [0,1,64]:
            p=prove(q,r,None,time.perf_counter()+5,orders,tt,rotations=True)
            assert p['optimal'] and len(p['solution'])==len(ball[r])
            check(q,dict(state=r.hex(),proof=p))
    cases=json.loads((BASE/'cases.json').read_text())
    raw=bytes.fromhex(cases[17]['state'])
    ref=next(r['solution'] for r in json.loads((BASE/'evidence/chapter2_paired.json').read_text())['rows'] if r['case_id']==cases[17]['id'])
    p=prove(q,raw,ref,time.perf_counter()+10,nodes=5);assert not p['optimal'] and p['lower']==max(map(max,p['root_probes']))
    check(q,dict(state=raw.hex(),proof=p))
    wrong=copy.deepcopy(p);wrong['lower']+=1
    try:check(q,dict(state=raw.hex(),proof=wrong))
    except ValueError:pass
    else:raise AssertionError('accepted falsified lower bound')
    p=prove(q,start,[],time.perf_counter()+1);assert p['optimal'] and not p['contours']
    for w,c in json.loads((BASE/'results/superflip_certificates.json').read_text()).items():
        sf=SOCCube();sf.edge_flip[:]=1;sf.u_center=int(w);raw=pack(sf)
        assert raw.hex()==c['state'] and len(c['solution'])==20 and verify(raw,c['solution'])
    print('PASS: independent radius-3 BFS',len(ball),'states, all replayed; 144 randomized order/TT certificates; interrupted and falsified proofs; four Superflip lifts.')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--pdb',default=str(BASE/'pdb-v2'));a.add_argument('--v2',action='store_true');a.add_argument('--cuda-v2',action='store_true');a.add_argument('--v3',action='store_true');a.add_argument('--cuda-v3',action='store_true');args=a.parse_args();test(args.pdb)
    if args.v2:
        from test_perimeter import test_v2
        test_v2(args.pdb)

    if args.cuda_v2:
        from test_perimeter import test_cuda
        test_cuda()

    if args.v3 or args.cuda_v3:
        from test_v3 import test as test_upgrade
        test_upgrade(args.pdb,args.cuda_v3)
