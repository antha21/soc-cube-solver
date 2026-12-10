"""State-only hybrid_v2 worker. Frozen model and verified tables load outside the search clock."""
import json
import platform
import sys
import time
from pathlib import Path
import psutil
from bidir import Frontier, GOAL, search
from exact import CHECKPOINT, digest, prove
from perimeter import PerimeterCore
from states import ACTION_NAMES, decode, verify

def run_v2(cfg):
    t0=time.perf_counter();raw=bytes.fromhex(cfg['state']);decode(raw)
    cap=float(cfg['seconds'])
    fraction=cfg.get('beam_fraction',0.5)
    if not 0<fraction<1 or not 0<cap<float('inf'):raise ValueError('invalid stage budgets')
    cpu=cfg['device']=='cpu';version=None
    core=PerimeterCore(cfg['pdb'],cfg['ball_dir'],cfg['ball_radius'],cfg['omp_threads'])
    if digest(cfg['weights'])!=CHECKPOINT:raise ValueError('frozen checkpoint mismatch')
    if cpu:
        from frozen_cpu import FrozenCPU
        model=FrozenCPU(cfg['weights']);evaluate=model.evaluate;hardware=platform.processor() or platform.machine()
        backend='numpy-fp32'
    else:
        import torch
        from deepcube.model import load_checkpoint
        from neural import Guide
        if not torch.cuda.is_available():raise RuntimeError('CUDA requested and unavailable')
        torch.manual_seed(20261119);device=torch.device('cuda');hardware=torch.cuda.get_device_name(device)
        version=str(torch.__version__);torch.cuda.reset_peak_memory_stats()
        net,_=load_checkpoint(cfg['weights'],device);guide=Guide(net,device,4096);model=guide.solver
        evaluate=guide.evaluate_bidir;torch.cuda.synchronize();backend='torch-cuda-fp32'
    start=time.perf_counter();deadline=start+cap;beam_end=start+cap*fraction
    first=None;inc=None
    def emit(kind,**fields):
        if cfg.get('journal'):
            with open(cfg['journal'],'a',encoding='utf8') as f:
                f.write(json.dumps(dict(event=kind,elapsed=time.perf_counter()-start,**fields))+'\n')
    def accept(path,source):
        nonlocal inc,first
        now=time.perf_counter()
        if now<=deadline and (inc is None or len(path)<len(inc)):
            inc=list(path)
            if first is None:first=now-start
            emit('verified_incumbent',source=source,solution=inc)
    # A small forward beam preserves a fallback incumbent while the wide fronts meet.
    warm_end=min(beam_end,start+min(4.,cap*.10));width=cfg.get('bidir_width',16384)
    if raw==GOAL:verify(raw,[]);accept([],'identity')
    if not cpu and inc is None:
        path=guide.beam(raw,1024,warm_end)
        if path is not None and time.perf_counter()<=warm_end:accept(path,'beam1024')
    elif inc is None:
        warm=Frontier(raw)
        try:
            for _ in range(28):
                if not warm.step(evaluate,128,warm_end,None):break
                i=warm.words and next((i for i,k in enumerate(warm.m.view('V41').ravel().tolist()) if k==GOAL),None)
                if i is not None:
                    path=[ACTION_NAMES[a] for a in warm.words[i]];verify(raw,path)
                    if time.perf_counter()<=warm_end:accept(path,'cpu_policy128')
                    break
        except TimeoutError:pass
    stats={}
    if inc!=[]:
        _,stats=search(raw,evaluate,beam_end,width,cfg.get('bidir_depth',14),accept,inc)
    neural_seconds=time.perf_counter()-start
    def checkpoint(e):
        if e['row']['outcome']=='found' and e['row']['credited']:accept(e['solution'],'perimeter')
        emit('bound',**e)
    proof=prove(core,raw,inc,deadline,tt=cfg['tt_slots'],nodes=cfg['nodes'],rotations=True,emit=checkpoint)
    end=time.perf_counter();sol=proof['solution']
    if sol is not None:verify(raw,sol)
    mem=psutil.Process().memory_info()
    if hasattr(mem,'peak_wset'):rss=mem.peak_wset
    else:
        import resource
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    core.close()
    return dict(mode='hybrid_v2',state=raw.hex(),solution=sol,upper=proof['upper'],lower=proof['lower'],
        optimal=proof['optimal'],proof=proof,bidirectional=stats,backend=backend,search_seconds=end-start,
        wall_cap_seconds=cap,cap_overrun_seconds=max(0.,end-deadline),first_verified_seconds=first,
        initialization_seconds=start-t0,worker_seconds=time.perf_counter()-t0,neural_search_seconds=neural_seconds,
        ordering_seconds=0.,verified_stickers=sol is not None,verified_cubies=sol is not None,
        peak_rss_bytes=int(rss),peak_cuda_allocated_bytes=0 if cpu else torch.cuda.max_memory_allocated(),
        peak_cuda_reserved_bytes=0 if cpu else torch.cuda.max_memory_reserved(),network_evaluations=model.evaluated_states,
        hardware=hardware,device=cfg['device'],platform=platform.platform(),torch_version=version,checkpoint_sha256=CHECKPOINT)
