"""State-only anytime solver with a resumable CPU proof and a bounded GPU incumbent stage."""
import json
import platform
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import psutil
from bidir import search
from exact import CHECKPOINT,digest,prove
from orbit_upper import transport
from states import ACTION_NAMES,decode,verify
from v4_args import settings
from v4_core import V4Core,inverse_state,inverse_word

def host_peak():
    mem=psutil.Process().memory_info()
    if hasattr(mem,'peak_wset'):
        return int(mem.peak_wset)
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform=='darwin' else 1024)

def run(cfg):
    start_process=cfg['process_origin']
    cap=float(cfg['seconds'])
    deadline=start_process+cap-min(1.5,cap*.05)
    raw=bytes.fromhex(cfg['state'])
    decode(raw)
    opts=settings(cfg)
    core=V4Core(cfg['pdb'],cfg['ball_dir'],cfg['ball_radius'],cfg['omp_threads'],cfg['boundary_dir'])
    try:
        return solve_loaded(core,raw,cfg,opts,start_process,deadline)
    finally:
        core.close()

def solve_loaded(core,raw,cfg,opts,origin,deadline):
    clock=time.perf_counter
    def journal(event,**data):
        if cfg.get('journal'):
            with open(cfg['journal'],'a',encoding='utf8') as f:
                f.write(json.dumps(dict(event=event,process_elapsed=clock()-origin,**data))+'\n')

    started=clock()
    core.configure(0,opts['boundary'])
    lock=threading.Lock()
    best=None
    sources=[]
    def accept(word,source,end):
        nonlocal best
        if word is None:
            return
        verify(raw,word)
        with lock:
            now=clock()
            if now<=end and (best is None or len(word)<len(best)):
                best=list(word)
                sources.append(dict(source=source,length=len(word),process_seconds=now-origin))
                journal('verified_incumbent',source=source,solution=best)

    pre_end=min(deadline,started+opts['pre'])
    distances,suffix=core.suffixes(np.frombuffer(raw,np.uint8).reshape(1,41))
    if distances[0]>=0:
        accept([ACTION_NAMES[a] for a in suffix[0,:distances[0]]],'exact_root_ball',deadline)
    pre=prove(core,raw,best,pre_end,nodes=None,tt=0,max_depth=14,rotations=True)
    if pre['solution'] is not None:
        accept(pre['solution'],'exact_prepass',deadline)
    segments=[dict(stage='prepass',orientation='forward',certificate=pre)]
    journal('prepass',lower=pre['lower'],upper=pre['upper'])
    after_pre=clock()
    stage_end=min(deadline,after_pre+opts['beam'])
    work_end=max(after_pre,stage_end-.10)
    stats={}
    phase={}
    backend='native'
    hardware=platform.machine()
    torch_version=None
    allocated=reserved=evaluations=0
    beam_ran=False

    def phase_search():
        # One CPU incumbent worker overlaps neural inference. It never prunes an exact contour.
        phase_end=min(work_end,after_pre+4.)
        word,visits=core.phase_path(raw,29,phase_end)
        phase['visits']=visits
        accept(word,'two_phase',stage_end)
        if clock()<work_end:
            phase['transport']=transport(raw,core.phase_path,work_end,
                lambda w,source:accept(w,source,stage_end),len(best) if best is not None else None)

    if not pre['optimal'] and stage_end>clock():
        beam_ran=True
        if digest(cfg['weights'])!=CHECKPOINT:
            raise ValueError('frozen checkpoint mismatch')
        with ThreadPoolExecutor(max_workers=1) as pool:
            assistance=pool.submit(phase_search)
            guide=None
            if cfg['device']=='cuda':
                import torch
                from deepcube.model import load_checkpoint
                from neural import Guide
                if not torch.cuda.is_available():
                    raise RuntimeError('CUDA requested but unavailable')
                torch.manual_seed(20261119)
                torch.set_num_threads(cfg.get('threads',2))
                torch.cuda.reset_peak_memory_stats()
                hardware=torch.cuda.get_device_name()
                torch_version=str(torch.__version__)
                model,_=load_checkpoint(cfg['weights'],torch.device('cuda'))
                guide=Guide(model,torch.device('cuda'),cfg['eval_chunk'])
                backend='cuda-fp16' if opts['fp16'] else 'cuda-fp32'
                def evaluate(indices,end):
                    with torch.autocast('cuda',dtype=torch.float16,enabled=opts['fp16']):
                        return guide.evaluate_bidir(indices,end)
                if clock()<work_end:
                    with torch.autocast('cuda',dtype=torch.float16,enabled=opts['fp16']):
                        warm=guide.beam(raw,1024,min(work_end,clock()+1.25))
                    accept(warm,'beam1024',stage_end)
                model_counter=guide.solver
            else:
                from frozen_cpu import FrozenCPU
                model_counter=FrozenCPU(cfg['weights'])
                evaluate=model_counter.evaluate
                backend='numpy-fp32'
            if clock()<work_end and (best is None or len(best)>pre['lower']):
                _,stats=search(raw,evaluate,work_end,opts['width'],24,
                    lambda w,source:accept(w,source,stage_end),best,
                    join=core.suffixes if opts['join'] else None,back_depth=opts['back_depth'],improvements_only=True)
            assistance.result()
            evaluations=model_counter.evaluated_states
            if torch_version:
                allocated=torch.cuda.max_memory_allocated()
                reserved=torch.cuda.max_memory_reserved()
    after_beam=clock()
    lower=pre['lower']
    orient=None
    if not pre['optimal']:
        needs_tree=(best is None or lower<len(best)) and clock()<deadline
        if needs_tree:
            core.configure(opts['tt_mib'],opts['boundary'])
        orient=core.orientation(raw,lower,enabled=opts['inverse'] and needs_tree)
        inverse=orient['selected']=='inverse'
        root=inverse_state(raw) if inverse else raw
        initial=inverse_word(best) if inverse else best
        def progress(e):
            if e['row']['credited'] and e['row']['outcome']=='found':
                word=inverse_word(e['solution']) if inverse else e['solution']
                accept(word,'exact_main',deadline)
            journal('contour',orientation=orient['selected'],bound=e['row']['bound'],
                    outcome=e['row']['outcome'],credited=e['row']['credited'],lower=e['lower'])
        final=prove(core,root,initial,deadline,nodes=None,tt=0,rotations=True,prior_lower=lower,emit=progress)
        segments.append(dict(stage='main',orientation=orient['selected'],certificate=final))
        lower=final['lower']
        best=inverse_word(final['solution']) if inverse else final['solution']
    if best is not None:
        verify(raw,best)
    end=clock()
    upper=len(best) if best is not None else None
    result=dict(solution=best,upper=upper,lower=lower,optimal=upper is not None and upper==lower)
    proof=dict(format='SOC-anytime-v4',segments=segments,orientation_probe=orient,**result)
    return dict(mode='hybrid_v4',state=raw.hex(),proof=proof,**result,device=cfg['device'],backend=backend,
        hardware=hardware,torch_version=torch_version,checkpoint_sha256=CHECKPOINT if beam_ran else None,
        profile=cfg.get('v4_profile','full'),effective=opts,incumbents=sources,phase=phase,bidirectional=stats,
        prepass_seconds=after_pre-started,beam_seconds=after_beam-after_pre,beam_budget_seconds=opts['beam'],
        beam_overrun_seconds=max(0.,after_beam-stage_end) if beam_ran else 0.,proof_stage_seconds=end-after_beam,
        initialization_seconds=started-origin,search_seconds=end-started,wall_cap_seconds=cfg['seconds'],
        first_verified_seconds=sources[0]['process_seconds'] if sources else None,
        peak_rss_bytes=host_peak(),peak_cuda_allocated_bytes=allocated,peak_cuda_reserved_bytes=reserved,
        network_evaluations=evaluations,verified_stickers=best is not None,verified_cubies=best is not None)
