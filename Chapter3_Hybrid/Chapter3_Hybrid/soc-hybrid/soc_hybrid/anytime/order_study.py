"""Proof-stage ablation with recorded neural incumbents and fresh ADI ordering."""
import argparse,json,time,sys,platform
from concurrent.futures import ProcessPoolExecutor
from exact import *
def block(args):
    labels,pdb,checkpoint,secs=args
    import torch,psutil
    from deepcube.model import load_checkpoint
    from neural import Guide
    torch.set_num_threads(1)
    inputs={r['id']:bytes.fromhex(r['state']) for r in json.loads((BASE/'cases.json').read_text())}
    seeds={r['case_id']:r['solution'] for r in json.loads((BASE/'evidence/chapter2_paired.json').read_text())['rows'] if r['regime']=='time'}
    if digest(checkpoint)!=CHECKPOINT:raise ValueError('bad checkpoint')
    c=Core(pdb);model,_=load_checkpoint(checkpoint,torch.device('cpu'));g=Guide(model,torch.device('cpu'),4096)
    for label in labels:
        raw=inputs[label];start=time.perf_counter();deadline=start+secs
        verify(raw,seeds[label]);orders=g.order(raw,deadline,2) if max(c.bounds(raw)[0])<len(seeds[label]) else b''
        proof=prove(c,raw,seeds[label],deadline,orders)
        mem=psutil.Process().memory_info()
        if hasattr(mem,'peak_wset'): rss=mem.peak_wset
        else:
            import resource
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
        row=dict(case=label,state=raw.hex(),mode='archived_incumbent_fresh_policy_cpu',platform=platform.platform(),seconds_cap=secs,
          search_seconds=time.perf_counter()-start,proof=proof,peak_rss_bytes=int(rss),
          peak_cuda_allocated_bytes=0,peak_cuda_reserved_bytes=0)
        (BASE/'results'/('ordered_'+label+'.json')).write_text(json.dumps(row,indent=2))
        print(label,proof['lower'],proof['upper'],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--pdb',required=True);ap.add_argument('--weights',required=True)
    ap.add_argument('--jobs',type=int,default=4);ap.add_argument('--seconds',type=float,default=60);a=ap.parse_args()
    ids=[r['id'] for r in json.loads((BASE/'cases.json').read_text())][:35]
    with ProcessPoolExecutor(a.jobs) as pool:list(pool.map(block,[(ids[i::a.jobs],a.pdb,a.weights,a.seconds) for i in range(a.jobs)]))
