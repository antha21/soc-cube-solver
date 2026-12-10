"""Paired inference with exact tied ranks, Monte Carlo sign flips and stratified bootstrap."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from v4_evidence import BASE,PAIRED,STATES,study,load_v4
from v4_args import PROFILES

BASELINES=('I Dual','II Beam','III Beam8192','III Fixed','III V2','III V3')
RESAMPLES=10000
SEED=20261201

def signed_rank(diffs):
    """Two-sided exact conditional distribution. Zero differences are dropped."""
    d=[int(v) for v in diffs if v]
    order=sorted(range(len(d)),key=lambda i:abs(d[i]))
    ranks=[0]*len(d);start=0
    while start<len(order):
        end=start+1
        while end<len(order) and abs(d[order[start]])==abs(d[order[end]]):end+=1
        for idx in order[start:end]:ranks[idx]=start+1+end
        start=end
    summed=sum(ranks)
    observed=abs(2*sum(r for r,x in zip(ranks,d) if x>0)-summed)
    ways=[0]*(summed+1);ways[0]=1
    for rank in ranks:
        for j in range(summed,rank-1,-1):ways[j]+=ways[j-rank]
    extreme=sum(n for j,n in enumerate(ways) if abs(2*j-summed)>=observed)
    return extreme/(1<<len(d))

def contrast(target,control,name,endpoint):
    factor=1000000 if endpoint=='search' else 1
    keys=[k for k in PAIRED if k in target and k in control and target[k].get(endpoint) is not None
          and control[k].get(endpoint) is not None]
    a=np.array([round(target[k][endpoint]*factor) for k in keys],dtype=np.int64)
    b=np.array([round(control[k][endpoint]*factor) for k in keys],dtype=np.int64)
    d=a-b
    result=dict(comparison=name,endpoint=endpoint,n=len(keys),nonzero=int(np.count_nonzero(d)),case_ids=keys)
    if not len(d):return dict(result,mean_difference=None,ci95=None,wilcoxon_exact=None,permutation_mc=None)
    salt=int.from_bytes(hashlib.sha256((name+' '+endpoint).encode()).digest()[:8],'little')
    rng=np.random.default_rng(SEED+salt)
    signs=2*rng.integers(0,2,size=(RESAMPLES,len(d)),dtype=np.int8)-1
    exceed=int(np.count_nonzero(np.abs(signs@d)>=abs(int(d.sum()))))
    boot=np.zeros(RESAMPLES,dtype=np.int64)
    for k in sorted({STATES[i]['k'] for i in keys}):
        tier=d[[STATES[i]['k']==k for i in keys]]
        boot+=rng.choice(tier,size=(RESAMPLES,len(tier)),replace=True).sum(axis=1)
    ci=np.percentile(boot/(len(d)*factor),[2.5,97.5]).tolist()
    return dict(result,mean_difference=float(d.mean()/factor),ci95=ci,wilcoxon_exact=signed_rank(d),
                permutation_mc=(1+exceed)/(RESAMPLES+1),zero_convention='discard for ranks; retain for means')

def holm(rows,key):
    ranked=sorted([r for r in rows if r[key] is not None],key=lambda r:r[key])
    high=0.
    for i,r in enumerate(ranked):
        high=max(high,min(1.,(len(ranked)-i)*r[key]));r[key+'_holm']=high

def analyze(data,run=None,controls=None):
    groups=data['rows'];target='III V4' if run else 'III V3'
    tests=[contrast(groups[target],groups[name],name,e) for name in BASELINES if name!=target for e in ('length','search')]
    for k in ('wilcoxon_exact','permutation_mc'):holm(tests,k)
    sequence=['III Fixed','III V2','III V3']+(['III V4'] if run else [])
    history=[]
    for prev,nxt in zip(sequence,sequence[1:]):
        ids=[k for k in PAIRED if k in groups[prev] and k in groups[nxt]]
        history.append(dict(previous=prev,current=nxt,matched=len(ids),
            certified_before=sum(bool(groups[prev][k]['optimal']) for k in ids),
            certified_after=sum(bool(groups[nxt][k]['optimal']) for k in ids),
            length_difference=contrast(groups[nxt],groups[prev],nxt+' vs '+prev,'length')['mean_difference'],
            search_difference=contrast(groups[nxt],groups[prev],nxt+' vs '+prev,'search')['mean_difference']))
    controls_data=[]
    for profile in PROFILES[1:]:
        path=Path(controls)/profile if controls else None
        if run and path and (path/'run.json').is_file():
            rows=load_v4(path,profile)
            for e in ('length','search'):
                controls_data.append(dict(profile=profile,**contrast(groups['III V4'],rows,profile,e)))
    for k in ('wilcoxon_exact','permutation_mc'):holm(controls_data,k)
    return dict(target=target,sign='target minus comparator',resamples=RESAMPLES,seed=SEED,tests=tests,
                version_sequence=history,component_comparisons=controls_data,
                missing_control_profiles=[p for p in PROFILES[1:] if p not in {r['profile'] for r in controls_data}])

def save(result,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/'paired_statistics.json').write_text(json.dumps(result,indent=2)+'\n')
    fields=['comparison','endpoint','n','nonzero','mean_difference','ci95','wilcoxon_exact','wilcoxon_exact_holm','permutation_mc','permutation_mc_holm']
    with (out/'paired_statistics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(result['tests'])

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path);ap.add_argument('--controls',type=Path)
    ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    save(analyze(study(a.run),a.run,a.controls),a.out)
