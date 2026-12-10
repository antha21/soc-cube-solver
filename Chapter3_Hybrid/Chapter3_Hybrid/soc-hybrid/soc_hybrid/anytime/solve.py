"""Single state command-line entry point for the anytime solver."""
import time
LAUNCH=time.perf_counter()
import argparse,json
from pathlib import Path
from exact import BASE
from worker import run
def main():
    ap=argparse.ArgumentParser(description='SOC hybrid: solve a 41-byte env-v2 state and report its certified interval')
    ap.add_argument('--state-hex',required=True);ap.add_argument('--mode',choices=['dual','dual_tt','beam1024','beam8192','bwas','hybrid_fixed','hybrid_ordered','hybrid_v2','hybrid_v3','hybrid_v4'],default='hybrid_ordered')
    ap.add_argument('--pdb',default=str(BASE/'pdb-v2'));ap.add_argument('--weights',default=str(BASE/'deepcube_soc_checkpoint.pt'));ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    ap.add_argument('--seconds',type=float,default=60);ap.add_argument('--width',type=int,choices=[1024,8192],default=1024)
    ap.add_argument('--journal',type=Path);ap.add_argument('--output',type=Path);
    from v2_args import add_v2_args
    from v4_args import add_v4_args
    add_v4_args(ap)
    from v3_args import add_v3_args
    add_v2_args(ap);add_v3_args(ap);ap.add_argument('--threads',type=int,default=2);a=ap.parse_args()
    cfg=dict(state=a.state_hex,mode=a.mode,pdb=a.pdb,weights=a.weights,device=a.device,seconds=a.seconds,width=a.width,
             tt_slots=65536,ordering_levels=2,nodes=500000000,bwas_batch=256,bwas_weight=.8,yaw_root=True)
    cfg.update({k:getattr(a,k) for k in ('ball_dir','ball_radius','omp_threads','bidir_width','bidir_depth','beam_fraction')})
    if a.mode in ('hybrid_v3','hybrid_v4'):
        cfg.update({k:getattr(a,k) for k in ('v3_width','eval_chunk','tt_mib','stage1_seconds','transport_seconds','phase_seconds','warm_seconds','boundary_dir','threads')})
        cfg['process_origin']=LAUNCH
        cfg.update({k:getattr(a,k) for k in ('v4_profile','v4_prepass','v4_beam_seconds','v4_tt_mib')})
    if a.journal:
        a.journal.parent.mkdir(parents=True,exist_ok=True);a.journal.touch(exist_ok=False);cfg['journal']=str(a.journal)
    text=json.dumps(run(cfg),indent=2)
    if a.output:a.output.write_text(text+'\n')
    print(text)
if __name__=='__main__':main()
