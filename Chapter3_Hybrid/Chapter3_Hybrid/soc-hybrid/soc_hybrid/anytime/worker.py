"""One isolated trial. No access to case metadata by the solver interface."""
import sys,json,time,platform,os,math
import psutil
from exact import *
from states import *
def run(config):
    if config['mode']=='hybrid_v4':
        from v4_worker import run as run_v4
        return run_v4(config)
    if config['mode']=='hybrid_v3':
        from v3_worker import run as run_v3
        return run_v3(config)
    if config['mode']=='hybrid_v2':
        from v2_worker import run_v2
        return run_v2(config)
    t0=time.perf_counter();raw=bytes.fromhex(config['state']);decode(raw)
    mode=config['mode'];neural=mode not in ('dual','dual_tt');symbolic=mode in ('dual','dual_tt','hybrid_fixed','hybrid_ordered')
    if mode not in ('dual','dual_tt','beam1024','beam8192','bwas','hybrid_fixed','hybrid_ordered'):raise ValueError(mode)
    seconds=float(config['seconds'])
    if not math.isfinite(seconds) or seconds<=0:raise ValueError('invalid seconds')
    cuda=config['device']=='cuda' and neural
    core=Core(config['pdb']) if symbolic else None
    guide=None;hardware=platform.processor() or platform.machine();torch_version=None
    if neural:
        import torch
        from deepcube.model import load_checkpoint
        from neural import Guide
        if digest(config['weights'])!=CHECKPOINT:raise ValueError('checkpoint SHA-256 mismatch')
        if cuda and not torch.cuda.is_available():raise RuntimeError('CUDA device unavailable')
        if cuda:hardware=torch.cuda.get_device_name()
        torch_version=str(torch.__version__);torch.manual_seed(20261119)
        torch.set_num_threads(config.get('threads',2))
        if cuda:torch.cuda.reset_peak_memory_stats()
        device=torch.device(config['device'])
        model,_=load_checkpoint(config['weights'],device);guide=Guide(model,device,4096)
        if cuda:torch.cuda.synchronize()
    def event(kind,**data):
        if config.get('journal'):
            with open(config['journal'],'a',encoding='utf-8') as f:
                f.write(json.dumps(dict(event=kind,elapsed=time.perf_counter()-start,**data))+'\n');f.flush()
    start=time.perf_counter();deadline=start+seconds
    sol=None;proof=None;accepted=None;first=None;neural_time=None;order_time=0.;orderbytes=b''
    if guide:
        if mode=='bwas':
            sol=guide.bwas(raw,deadline,config['bwas_batch'],config['bwas_weight'])
        else:
            width=8192 if mode=='beam8192' else 1024 if mode=='beam1024' else config['width']
            sol=guide.beam(raw,width,deadline)
        neural_time=time.perf_counter()-start
        if sol is not None and time.perf_counter()<=deadline:
            first=neural_time;accepted=list(sol);event('verified_incumbent',solution=sol)
        else:sol=None
    if core and time.perf_counter()<deadline:
        # Probe equality before spending any ordering inference budget.
        rotations=bool(config.get('yaw_root',False)) and mode!='dual'
        lbs=core.bounds(raw,rotations);lb=max(map(max,lbs))
        if mode=='hybrid_ordered' and (sol is None or lb<len(sol)) and time.perf_counter()<deadline:
            t=time.perf_counter();orderbytes=guide.order(raw,deadline,config['ordering_levels']);order_time=time.perf_counter()-t
        # Persist a state-based specification before the first contour.
        event('proof_start',state=raw.hex(),root_probes=lbs,initial_incumbent=sol,orders_hex=orderbytes.hex(),
              tt_slots=config['tt_slots'] if mode!='dual' else 0,pdb_sha256=HASHES)
        def checkpoint(e):
            nonlocal first
            if e['row']['outcome']=='found' and e['row'].get('credited') and first is None and time.perf_counter()<=deadline:first=time.perf_counter()-start
            event('bound',**e)
        proof=prove(core,raw,sol,deadline,orderbytes,config['tt_slots'] if mode!='dual' else 0,
                    config['nodes'],rotations=rotations,emit=checkpoint)
        sol=proof['solution']
    end=time.perf_counter()
    # Record the native decision time separately from the cost of serializing rows.
    if cuda:torch.cuda.synchronize()
    m=psutil.Process().memory_info()
    if hasattr(m,'peak_wset'):rss=m.peak_wset
    else:
        import resource
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    result=dict(mode=mode,state=raw.hex(),solution=sol,upper=None if sol is None else len(sol),lower=proof['lower'] if proof else 0,
                optimal=bool(proof and proof['optimal']),proof=proof,search_seconds=end-start,wall_cap_seconds=seconds,
                cap_overrun_seconds=max(0.,end-deadline),first_verified_seconds=first,initialization_seconds=start-t0,
                worker_seconds=time.perf_counter()-t0,neural_search_seconds=neural_time,ordering_seconds=order_time,
                verified_stickers=sol is not None,verified_cubies=sol is not None,peak_rss_bytes=int(rss),
                peak_cuda_allocated_bytes=int(torch.cuda.max_memory_allocated()) if cuda else 0,
                peak_cuda_reserved_bytes=int(torch.cuda.max_memory_reserved()) if cuda else 0,
                network_evaluations=guide.solver.evaluated_states if guide else 0,
                hardware=hardware,device=config['device'] if neural else 'cpu',platform=platform.platform(),torch_version=torch_version,
                checkpoint_sha256=CHECKPOINT if neural else None)
    if sol is not None:verify(raw,sol)
    if core:core.close()
    return result
if __name__=='__main__':print(json.dumps(run(json.load(sys.stdin))))
