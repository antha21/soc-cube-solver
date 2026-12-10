"""Cold-clock V3 worker. The inference request contains one packed state and public parameters."""
import json, platform, sys, time
import numpy as np
import psutil
from bidir import GOAL, search
from exact import CHECKPOINT,digest,prove
from states import ACTION_NAMES,decode,verify
from v3_core import V3Core
from orbit_upper import transport

def run(cfg):
    entered=time.perf_counter();origin=cfg['process_origin'];cap=float(cfg['seconds'])
    deadline=origin+cap-min(1.5,cap*.05)
    raw=bytes.fromhex(cfg['state']);decode(raw)
    phase_visits=0;cpu=cfg['device']=='cpu';net=None;version=None;backend='native';hardware=platform.machine()
    core=V3Core(cfg['pdb'],cfg['ball_dir'],cfg['ball_radius'],cfg['omp_threads'],cfg['boundary_dir'],cfg['tt_mib'])
    if digest(cfg['weights'])!=CHECKPOINT:raise ValueError('frozen checkpoint digest mismatch')
    start=time.perf_counter();beam_end=min(deadline,start+min(cfg['stage1_seconds'],max(0.,(deadline-start)*.57)))
    inc=None;first=None;stats={};sources=[]
    def emit(kind,**kw):
        if cfg.get('journal'):
            with open(cfg['journal'],'a',encoding='utf8') as f:
                f.write(json.dumps(dict(event=kind,process_elapsed=time.perf_counter()-origin,**kw))+'\n')
    def accept(path,source):
        nonlocal inc,first
        if path is None or (inc is not None and len(path)>=len(inc)):return
        verify(raw,path);now=time.perf_counter()
        if now>=deadline:return
        inc=list(path);sources.append([source,len(inc)])
        if first is None:first=now-origin
        emit('verified_incumbent',source=source,solution=inc)
    ds,words=core.suffixes(np.frombuffer(raw,np.uint8).reshape(1,41))
    if ds[0]>=0:accept([ACTION_NAMES[a] for a in words[0,:ds[0]]],'exact_root_ball')
    transported={}
    if ds[0]<0 and time.perf_counter()<beam_end:
        if cpu:
            from frozen_cpu import FrozenCPU
            net=FrozenCPU(cfg['weights']);evaluate=net.evaluate;backend='numpy-fp32'
        else:
            import torch
            from deepcube.model import load_checkpoint
            from neural import Guide
            if not torch.cuda.is_available():raise RuntimeError('CUDA requested and unavailable')
            torch.manual_seed(20261119);torch.set_num_threads(cfg['threads'])
            torch.cuda.reset_peak_memory_stats();hardware=torch.cuda.get_device_name();version=str(torch.__version__)
            device=torch.device('cuda');model,_=load_checkpoint(cfg['weights'],device)
            guide=Guide(model,device,cfg['eval_chunk']);net=guide.solver;backend='cuda-fp16'
            def evaluate(indices,end):
                with torch.autocast(device_type='cuda',dtype=torch.float16):
                    return guide.evaluate_bidir(indices,end)
            with torch.autocast(device_type='cuda',dtype=torch.float16):
                warm=guide.beam(raw,8192,min(beam_end,time.perf_counter()+cfg['warm_seconds']))
            accept(warm,'beam8192')
        if cfg['phase_seconds']>0 and time.perf_counter()<beam_end:
            path,phase_visits=core.phase_path(raw,len(inc) if inc is not None else 29,min(beam_end,time.perf_counter()+cfg['phase_seconds']))
            accept(path,'two_phase')
        if cfg.get('transport_seconds',0)>0 and time.perf_counter()<beam_end:
            transported=transport(raw,core.phase_path,min(beam_end,time.perf_counter()+cfg['transport_seconds']),accept,len(inc) if inc is not None else None)
        if time.perf_counter()<beam_end:
            _,stats=search(raw,evaluate,beam_end,cfg['v3_width'],24,accept,inc,join=core.suffixes,back_depth=14)
    neural_end=time.perf_counter()
    def log(e):
        if e['row']['outcome']=='found' and e['row']['credited']:accept(e['solution'],'exact_contour')
        emit('bound',**e)
    p=prove(core,raw,inc,deadline,nodes=None,tt=0,rotations=True,emit=log)
    end=time.perf_counter()
    mem=psutil.Process().memory_info()
    if hasattr(mem,'peak_wset'):rss=mem.peak_wset
    else:
        import resource
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    num=net.evaluated_states if net is not None else 0
    row=dict(mode='hybrid_v3',state=raw.hex(),proof=p,device=cfg['device'],hardware=hardware,backend=backend,
        search_seconds=end-start,process_origin_seconds=origin,initialization_seconds=start-origin,
        wall_cap_seconds=cap,search_deadline_seconds=deadline-origin,first_verified_seconds=first,
        stage1_seconds=neural_end-start,transport=transported,incumbents=sources,bidirectional=stats,phase_visits=phase_visits,
        network_evaluations=num,peak_rss_bytes=int(rss),peak_cuda_allocated_bytes=0,peak_cuda_reserved_bytes=0,
        torch_version=version,checkpoint_sha256=CHECKPOINT,verified_stickers=p['solution'] is not None,verified_cubies=p['solution'] is not None)
    if version:
        row.update(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
    row.update({k:p[k] for k in ('lower','upper','solution','optimal')})
    core.close();return row
