"""Launch isolated workers, persist one row per trial, and calculate paired results."""
import argparse,json,random,subprocess,sys,time,platform,hashlib,os
from pathlib import Path
from exact import BASE,digest,HASHES,CHECKPOINT
from states import decode,verify
MODES=['dual','beam1024','beam8192','bwas','hybrid_fixed','hybrid_ordered']
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--pdb',default=str(BASE/'pdb-v2'));ap.add_argument('--weights',default=str(BASE/'deepcube_soc_checkpoint.pt'))
    ap.add_argument('--device',choices=['cuda','cpu'],default='cuda');ap.add_argument('--seconds',type=float,default=60)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--ids',nargs='+');ap.add_argument('--cases',type=Path,default=BASE/'cases.json')
    ap.add_argument('--modes',nargs='+',choices=MODES+['dual_tt','hybrid_v2','hybrid_v3','hybrid_v4'],default=MODES)
    ap.add_argument('--width',type=int,choices=[1024,8192],default=1024);ap.add_argument('--ordering-levels',type=int,choices=[1,2,3],default=2)
    ap.add_argument('--yaw-root',action='store_true');ap.add_argument('--tt-slots',type=int,default=65536)
    ap.add_argument('--nodes',type=int,default=500000000);ap.add_argument('--bwas-batch',type=int,default=256)
    ap.add_argument('--bwas-weight',type=float,default=.8);ap.add_argument('--threads',type=int,default=2)
    from v2_args import add_v2_args
    add_v2_args(ap)
    from v4_args import add_v4_args
    add_v4_args(ap)
    from v3_args import add_v3_args
    add_v3_args(ap)
    a=ap.parse_args();a.out=a.out.resolve();cases=json.loads(a.cases.read_text())
    if a.ids:
        cases=[r for r in cases if r['id'] in a.ids]
        if set(a.ids)!={r['id'] for r in cases}:ap.error('unknown case')
    if not(0<a.seconds and 0<a.nodes and 0<=a.tt_slots<=10000000 and 0<a.bwas_batch and 0<a.bwas_weight<=1 and a.threads>0):ap.error('invalid search parameters')
    if a.v3_width<1 or a.eval_chunk<1 or not 0<=a.tt_mib<=2048 or min(a.phase_seconds,a.warm_seconds,a.stage1_seconds,a.transport_seconds)<0:ap.error('invalid V3 parameters')
    for r in cases:decode(bytes.fromhex(r['state']))
    a.out.mkdir(parents=True,exist_ok=False)
    cfg={k:v for k,v in vars(a).items() if k not in ('out','ids','modes','cases')}
    cfg['pdb']=str(Path(a.pdb).resolve());cfg['weights']=str(Path(a.weights).resolve())
    cfg['ball_dir']=str(Path(a.ball_dir).resolve())
    params=dict(config=cfg,case_sha256=digest(a.cases),cases=[r['id'] for r in cases],modes=a.modes,order_seed=20261119,host=platform.platform())
    if 'hybrid_v3' in a.modes:params['v3_effective_limits']=dict(visit_cap=None,process_seconds=a.seconds,worker_reserve_s=min(1.5,a.seconds*.05),forward_max_depth=24,backward_max_depth=14,forward_join_last_ply=16)
    if 'hybrid_v4' in a.modes:
        from v4_args import settings
        params['v4_effective_limits']=dict(**settings(cfg),visit_cap=None,process_seconds=a.seconds)
    (a.out/'protocol.json').write_text(json.dumps(params,indent=2))
    rng=random.Random(20261119);rows=[];t0=time.perf_counter()
    for case in cases:
        modes=list(a.modes);rng.shuffle(modes)
        for mode in modes:
            label=case['id'];journal=a.out/(label+'_'+mode+'.jsonl')
            if Path(label).name!=label or label in ('.','..'):raise ValueError('invalid case ID')
            # No scramble, K, label, reference solution or known distance in inference inputs.
            req=dict(cfg,state=case['state'],mode=mode,journal=str(a.out/'active.events'))
            t=time.perf_counter()
            if mode in ('hybrid_v3','hybrid_v4'):req.update(process_origin=t)
            try:p=subprocess.run([sys.executable,str(BASE/'worker.py')],input=json.dumps(req),text=True,capture_output=True,cwd=BASE,timeout=max(.001,t+a.seconds-time.perf_counter()) if mode in ('hybrid_v3','hybrid_v4') else None)
            except subprocess.TimeoutExpired:p=None
            if p is None:
                row=dict(mode=mode,state=case['state'],error='hard process timeout',lower=0,upper=None,optimal=False,solution=None)
                # Keep independently verified incumbents from the journal. A killed child
                # cannot publish a complete proof transcript or final resource counters.
                events=a.out/'active.events'
                if events.exists():
                    for line in events.read_text().splitlines():
                        try:event=json.loads(line)
                        except ValueError:continue
                        if event.get('event')=='verified_incumbent' and event['process_elapsed']<=a.seconds:
                            sol=event['solution'];verify(bytes.fromhex(case['state']),sol)
                            row.update(solution=sol,upper=len(sol),verified_stickers=True,verified_cubies=True)
            elif p.returncode:row=dict(mode=mode,state=case['state'],error=p.stderr[-5000:])
            else:row=json.loads(p.stdout)
            if (a.out/'active.events').exists():(a.out/'active.events').replace(journal)
            row.update(id=label,k=case.get('k'),process_seconds=time.perf_counter()-t);rows.append(row)
            outfile=a.out/(label+'_'+mode+'.json');outfile.write_text(json.dumps(row,indent=2))
            print(label,mode,'error' if 'error' in row else [row['lower'],row['upper']],flush=True)
    (a.out/'run.json').write_text(json.dumps(dict(wall_seconds=time.perf_counter()-t0,trials=len(rows),errors=sum('error' in r for r in rows)),indent=2))
    summarize(a.out,rows)
    if any('error' in r for r in rows):raise SystemExit('One or more trials failed; see error rows.')
def summarize(out,rows):
    import statistics
    from v4_core import contours
    prior=json.loads((BASE/'evidence/chapter1_60s_benchmark.json').read_text())['rows']
    ch2={r['case_id']:r for r in json.loads((BASE/'evidence/chapter2_paired.json').read_text())['rows'] if r['regime']=='time'}
    ch1={r['scramble']:r for r in prior if r['dual']}
    ref={k:ch1[v['scramble']] for k,v in ch2.items()}
    summary={}
    for mode in sorted({r['mode'] for r in rows}):
        a=[r for r in rows if r['mode']==mode];ok=[r for r in a if 'error' not in r]
        s=dict(trials=len(a),errors=len(a)-len(ok),solutions=sum(r['upper'] is not None for r in ok),certificates=sum(r['optimal'] for r in ok),
               total_process_seconds=sum(r['process_seconds'] for r in a),depths={})
        for k in (4,8,12,14,16,18,20):
            g=[r for r in ok if r['id'] in ch2 and r['k']==k]
            if not g:continue
            solved=[r for r in g if r['upper'] is not None]
            both=[r for r in g if r['optimal'] and ref[r['id']]['optimal'] and r['proof']]
            new=sum(sum(b['nodes'] for b in contours(r['proof'])) for r in both)
            old=sum(ref[r['id']]['nodes'] for r in both)
            s['depths'][k]=dict(observed=len(g),solutions=len(solved),certified=sum(r['optimal'] for r in g),
                mean_length_solved=statistics.mean(r['upper'] for r in solved) if solved else None,
                improved_vs_neural=sum(r['upper']<ch2[r['id']]['solution_length'] for r in solved),
                jointly_certified_cases=[r['id'] for r in both],ida_visits=new,archived_dual_visits=old,
                reduction_percent=100*(1-new/old) if old else None)
        summary[mode]=s
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()
