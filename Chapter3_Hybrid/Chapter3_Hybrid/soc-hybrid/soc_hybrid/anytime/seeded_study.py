"""Separate diagnostic: archived incumbents; no inference or benchmark credit."""
import argparse,platform,sys,time,json
from pathlib import Path
from exact import *
from states import verify
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pdb',required=True);ap.add_argument('--cases',nargs='+',required=True);ap.add_argument('--seconds',type=float,default=60);a=ap.parse_args()
    c=Core(a.pdb); inputs={r['id']:bytes.fromhex(r['state']) for r in json.loads((BASE/'cases.json').read_text())}
    seeds={r['case_id']:r['solution'] for r in json.loads((BASE/'evidence/chapter2_paired.json').read_text())['rows'] if r['regime']=='time'}
    seeds['sf0']=json.loads((BASE/'evidence/superflip_witness.json').read_text())['chapter2_adi_beam']['solution']
    for label in a.cases:
        raw=inputs[label]; start=time.perf_counter()
        def emit(event):
            with (BASE/'results'/('seeded_'+label+'.events.jsonl')).open('a') as f:f.write(json.dumps(event)+'\n')
        proof=prove(c,raw,seeds[label],start+a.seconds,emit=emit)
        row=dict(case=label,state=raw.hex(),mode='archived_incumbent_fixed_order_cpu_diagnostic',platform=platform.platform(),seconds_cap=a.seconds,
                 search_seconds=time.perf_counter()-start,proof=proof,peak_cuda_allocated_bytes=0,peak_cuda_reserved_bytes=0)
        import psutil
        m=psutil.Process().memory_info()
        if hasattr(m,'peak_wset'):row['peak_rss_bytes']=m.peak_wset
        else:
            import resource
            row['peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
        (BASE/'results'/('seeded_'+label+'.json')).write_text(json.dumps(row,indent=2))
        print(label,proof['lower'],proof['upper'],sum(x['nodes'] for x in proof['contours']),flush=True)
if __name__=='__main__':main()
