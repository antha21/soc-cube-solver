"""Paired Chapter I cases and fixed-seed evaluation holdout. Each trial is isolated."""
import argparse, hashlib, json, os, platform, random, subprocess, sys, threading, time
from pathlib import Path
EXPECTED = 'dc17dc1f98f512aeee97e735bd7db6c5ba663af16d3d1e68d0f55d0aecf571f0'
ROOT = Path(__file__).resolve().parents[1]

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def make_cases(base, trials, seed):
    from deepcube.soc_env import SOCCube, ACTION_NAMES
    paired = json.loads(Path(base).read_text(encoding='utf-8-sig'))
    seen = set()
    for row in paired:
        c=SOCCube(); c.apply_moves(row['scramble'].split()); seen.add(tuple(tuple(a.reshape(-1).tolist()) for a in c.arrays()))
    out = [dict(row, case_id=f'chapter1_{i:03d}', dataset='chapter1') for i,row in enumerate(paired)]
    rng = random.Random(seed)
    for k in (10,12,14,16,18,20):
        for sample in range(trials):
            while True:
                moves=[]; last=-1
                for _ in range(k):
                    a=rng.choice([a for a in range(18) if a//3 != last]); last=a//3; moves.append(ACTION_NAMES[a])
                c=SOCCube();c.apply_moves(moves)
                if tuple(tuple(a.reshape(-1).tolist()) for a in c.arrays()) not in seen:break
            seen.add(tuple(tuple(a.reshape(-1).tolist()) for a in c.arrays()))
            out.append(dict(case_id=f'holdout_{k}_{sample:03d}',dataset='holdout',k=k,sample=sample,scramble=' '.join(moves)))
    return out

def worker(req):
    t0=time.perf_counter()
    import psutil, torch
    from deepcube.model import load_checkpoint
    from deepcube.solve import parse_scramble_to_cube
    from deepcube.mcts_solver import DeepCubeMCTS
    from deepcube.geometry import replay
    process=psutil.Process(); peak=[process.memory_info().rss]; done=threading.Event()
    def sample():
        while not done.wait(.005): peak[0]=max(peak[0],process.memory_info().rss)
    thread=threading.Thread(target=sample,daemon=True);thread.start()
    row=dict(req['case'],regime=req['regime'],status='error',solution=None,solution_length=None,independent_replay=None)
    device=torch.device(req['device']); cuda=device.type=='cuda'; search_start=None
    try:
        torch.manual_seed(req['seed'])
        if cuda: torch.cuda.reset_peak_memory_stats(device)
        model,meta=load_checkpoint(req['weights'],device)
        cube=parse_scramble_to_cube(row['scramble'])
        solver=DeepCubeMCTS(model,device,verbose=False,beam_width=req['beam_width'],beam_depth=req['beam_depth'],eval_chunk=req['eval_chunk'])
        if cuda:torch.cuda.synchronize(device)
        row['initialization_wall_seconds']=time.perf_counter()-t0
        search_start=time.perf_counter()
        sol=solver.solve(cube,max_simulations=req['sims'],beam_only=req['beam_only'],
            seconds=req['seconds'] if req['regime']=='time' else None,
            max_evaluations=req['max_evaluations'] if req['regime']=='fixed' else None)
        if cuda:torch.cuda.synchronize(device)
        row['search_wall_seconds']=time.perf_counter()-search_start
        row['evaluated_states']=solver.evaluated_states;row['method']=solver.last_method;row['reason']=solver.last_reason
        if sol is not None:
            check=replay(row['scramble'].split(),sol);row['independent_replay']=check
            if not check['passed']: raise RuntimeError('Independent geometric replay failed')
            row.update(status='solved',solution=sol,solution_length=len(sol))
        else: row['status']='unsolved'
        row['optimality_certified']=False  # neural score is not an admissible proof
        row['cap_overrun_seconds']=max(0,row['search_wall_seconds']-req['seconds']) if req['regime']=='time' else None
    except Exception as exc:
        row.update(status='error',error=f'{type(exc).__name__}: {exc}')
        if search_start is not None:row['search_wall_seconds']=time.perf_counter()-search_start
    finally:
        peak[0]=max(peak[0],process.memory_info().rss);done.set();thread.join()
        mem=process.memory_info();os_peak=getattr(mem,'peak_wset',0)
        if os.name!='nt':
            import resource
            os_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
        row['peak_rss_bytes']=max(peak[0],os_peak)
        row['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated(device) if cuda and torch.cuda.is_available() else None
        row['peak_cuda_reserved_bytes']=torch.cuda.max_memory_reserved(device) if cuda and torch.cuda.is_available() else None
        row['worker_wall_seconds']=time.perf_counter()-t0
        row['torch_version']=str(torch.__version__);row['device']=str(device)
        row['gpu_name']=torch.cuda.get_device_name(device) if cuda and torch.cuda.is_available() else None
    return row

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--worker',action='store_true')
    ap.add_argument('--weights',default=str(ROOT/'deepcube_soc_checkpoint.pt'))
    ap.add_argument('--cases',default=str(ROOT/'data/cases.json'))
    ap.add_argument('--output',default='chapter2_results.json')
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--beam-depth',type=int,default=28);ap.add_argument('--beam-width',type=int,default=1024)
    ap.add_argument('--eval-chunk',type=int,default=4096);ap.add_argument('--sims',type=int,default=5000)
    ap.add_argument('--beam-only',action='store_true');ap.add_argument('--seconds',type=float,default=60)
    ap.add_argument('--max-evaluations',type=int,default=1000000)
    ap.add_argument('--heldout-per-depth',type=int,default=100);ap.add_argument('--seed',type=int,default=20261117)
    ap.add_argument('--regimes',nargs='+',choices=['fixed','time'],default=['fixed','time'])
    ap.add_argument('--limit',type=int,default=None,help='Smoke testing only; truncates case list')
    a=ap.parse_args()
    if a.worker:
        print(json.dumps(worker(json.load(sys.stdin))));return
    if min(a.beam_depth,a.beam_width,a.eval_chunk,a.max_evaluations,a.seconds)<=0 or a.heldout_per_depth<0:
        ap.error('Invalid budget')
    if sha(a.weights)!=EXPECTED:ap.error('Checkpoint hash differs from the frozen env-v2 checkpoint')
    cases=make_cases(a.cases,a.heldout_per_depth,a.seed)
    if a.limit is not None:cases=cases[:a.limit]
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    casepath=out.with_suffix('.cases.json');casepath.write_text(json.dumps(cases,indent=2))
    result=dict(schema='soc-chapter2-benchmark-v1',checkpoint_sha256=sha(a.weights),
        chapter1_cases_sha256=sha(a.cases),evaluation_cases_sha256=sha(casepath),settings=vars(a),
        platform=platform.platform(),python=sys.version,rows=[])
    start=time.perf_counter()
    def save():
        result['total_wall_seconds']=time.perf_counter()-start
        result['sum_trial_wall_seconds']=sum(r['process_wall_seconds'] for r in result['rows'])
        result['summary']={reg:dict(trials=sum(r['regime']==reg for r in result['rows']),
            solved=sum(r['regime']==reg and r['status']=='solved' for r in result['rows'])) for reg in a.regimes}
        tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2));os.replace(tmp,out)
    for i,case in enumerate(cases):
        regimes=a.regimes if i%2==0 else list(reversed(a.regimes))
        for reg in regimes:
            req=dict(vars(a),case=case,regime=reg,weights=str(Path(a.weights).resolve()))
            t=time.perf_counter()
            p=subprocess.run([sys.executable,'-m','deepcube.benchmark','--worker'],input=json.dumps(req),text=True,capture_output=True)
            try: row=json.loads(p.stdout)
            except Exception:row=dict(case,regime=reg,status='error',error=p.stderr[-4000:],returncode=p.returncode)
            row['process_wall_seconds']=time.perf_counter()-t
            result['rows'].append(row);save()
            print(case['case_id'],reg,row['status'],round(row['process_wall_seconds'],3),flush=True)
    save()
if __name__=='__main__':main()
