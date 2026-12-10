"""Native V4 contract tests use independent small balls, without touching workstation caches."""
import argparse
import copy
import itertools
import random
import tempfile
import time
from pathlib import Path
from exact import BASE,prove
from check_certificate import check
from perimeter import build
from states import SOCCube,pack,verify,ACTION_NAMES
from v3_core import boundary
from v4_core import V4Core,inverse_state,inverse_word
from v4_worker import run

def main(cuda=False):
    rng=random.Random(41)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        build(path,2)
        boundary(path,3)
        core=V4Core(BASE/'pdb-v2',path,2,4,path)
        try:
            # Compare the orientation selector against a Python enumeration of accepted prefixes.
            raw=pack(SOCCube().apply_moves(['R','U','F','D','L','R','F']))
            profile=core.orientation(raw,9)
            expected=[]
            from states import decode
            for start in (raw,inverse_state(raw)):
                included=[]
                for a,b in itertools.product(range(18),repeat=2):
                    if a//3==b//3 or (a//6==b//6 and b//3>a//3):continue
                    state=pack(decode(start).apply_moves([a,b]))
                    h=max(core.bounds(state)[0])
                    if h<=7:included.append(7-h)
                expected.append([243,len(included),sum(included)])
            assert profile['prefixes']==expected
            assert inverse_state(inverse_state(raw))==raw
            # Force an inverse traversal in a real, audited segment by selecting a root whose
            # smaller frontier is the inverse one. Compare its optimum to the known short word.
            for _ in range(150):
                word=[rng.choice(ACTION_NAMES) for _ in range(6)]
                raw=pack(SOCCube().apply_moves(word))
                pre=prove(core,raw,None,time.perf_counter()+1,nodes=None,tt=0,max_depth=0,rotations=True)
                probe=core.orientation(raw,pre['lower'])
                if probe['selected']=='inverse':break
            else:raise AssertionError('no asymmetric orientation fixture')
            core.configure(1,True)
            final=prove(core,inverse_state(raw),None,time.perf_counter()+5,nodes=None,tt=0,
                        prior_lower=pre['lower'],rotations=True)
            word=inverse_word(final['solution']);assert final['optimal'] and verify(raw,word)
            p=dict(format='SOC-anytime-v4',segments=[dict(stage='prepass',orientation='forward',certificate=pre),
                    dict(stage='main',orientation='inverse',certificate=final)],orientation_probe=probe,
                    solution=word,lower=len(word),upper=len(word),optimal=True)
            check(core,dict(state=raw.hex(),proof=p))
            broken=copy.deepcopy(p);broken['segments'][1]['certificate']['continued_lower']+=1
            try:check(core,dict(state=raw.hex(),proof=broken))
            except ValueError:pass
            else:raise AssertionError('accepted an unproved resumed bound')
            core.configure(1,False)
            assert core.search(raw,len(word),3.)['outcome']=='found'
        finally:core.close()
        cfg=dict(pdb=str(BASE/'pdb-v2'),ball_dir=tmp,boundary_dir=tmp,ball_radius=2,omp_threads=4,
                 seconds=12,device='cpu',weights=str(BASE/'deepcube_soc_checkpoint.pt'),eval_chunk=256,
                 v4_tt_mib=1,v3_width=128,threads=1)
        for word,pre_budget,beam_budget in [(['U','F'],2.,8.75),(['R','F','D','L','U','B'],0.,.35)]:
            cfg.update(state=pack(SOCCube().apply_moves(word)).hex(),process_origin=time.perf_counter(),
                       v4_prepass=pre_budget,v4_beam_seconds=beam_budget)
            row=run(cfg)
            assert row['optimal'] and verify(bytes.fromhex(row['state']),row['solution'])
            if pre_budget:assert row['backend']=='native' and row['network_evaluations']==0
            core=V4Core(cfg['pdb'],tmp,2,1,tmp)
            try:check(core,row)
            finally:core.close()
        if cuda:
            cfg.update(device='cuda',v4_prepass=0.,v4_beam_seconds=8.75,seconds=20.,
                       state=pack(SOCCube().apply_moves(['R','F','D','L','U','B'])).hex(),
                       process_origin=time.perf_counter())
            row=run(cfg)
            assert row['backend']=='cuda-fp16' and row['network_evaluations']>0
            assert row['solution'] is not None and verify(bytes.fromhex(row['state']),row['solution'])
            print('PASS: V4 FP16 CUDA worker and original-state sticker replay.')
    print('PASS: pre-pass CUDA bypass, native CPU continuation, inverse-word replay, 243 canonical prefixes per side, TT epoch isolation, disabled boundary filter, forged lower-bound rejection.')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cuda',action='store_true')
    main(parser.parse_args().cuda)
