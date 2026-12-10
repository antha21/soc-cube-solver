"""Offline comparison only. Inference never opens the reference run or witness archive."""
import argparse
import hashlib
import json
from pathlib import Path
from exact import BASE
from states import SOCCube,pack,verify

def read(p):return json.loads(p.read_text())
def compute(run,prior):
    cases={r['id']:r for r in read(BASE/'cases.json') if r['id'].startswith('sf') or r.get('k') in (16,18,20)}
    plan=read(run/'protocol.json')
    if set(plan['cases'])!=set(cases) or 'hybrid_v2' not in plan['modes']:raise ValueError('need the full 19-case matrix')
    out=[];historical={}
    sf=SOCCube();sf.edge_flip[:]=1;projection=pack(sf)[:40]
    refs=read(BASE/'results/superflip_certificates.json')
    for k,c in refs.items():
        raw=bytes.fromhex(c['state'])
        if raw[:40]!=projection or raw[40]!=int(k) or len(c['solution'])!=20:raise ValueError('historical witness')
        verify(raw,c['solution']);historical[k]=dict(state=c['state'],solution=c['solution'],distance=20,
            source='bundled witness plus ordinary Superflip lower bound')
    for label,c in cases.items():
        row=read(run/(label+'_hybrid_v2.json'));raw=bytes.fromhex(c['state'])
        if row.get('state')!=raw.hex() or 'error' in row:raise ValueError(label)
        paths=row['solution']
        if paths is not None:verify(raw,paths)
        p=row['proof'];negative=[]
        for b in p['contours']:
            if b['outcome']=='exhausted' and b['credited']:
                negative.append(dict(bound=b['bound'],branches=b['branches']))
        # Per-root counts and traces are deterministic for completed exclusions.
        logical=dict(state=raw.hex(),root_probes=p['root_probes'],root_in_time=p['root_in_time'],
            radius=p['perimeter']['radius'],ball_sha256=p['perimeter']['sha256'],tt_slots=p['tt_slots'],
            pdb_sha256=p['pdb_sha256'],exclusions=negative)
        sha=hashlib.sha256(json.dumps(logical,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        is_sf=raw[:40]==projection
        v=dict(id=label,k=c.get('k'),lower=row['lower'],upper=row['upper'],native_optimal=row['optimal'],
            projection_adjusted_lower=max(row['lower'],20 if is_sf else 0),
            projection_certified_fresh_20=bool(is_sf and paths is not None and len(paths)==20),
            exclusion_sha256=sha,first_verified_seconds=row['first_verified_seconds'],
            process_seconds=row['process_seconds'],search_seconds=row['search_seconds'],
            peak_rss_bytes=row['peak_rss_bytes'],peak_cuda_allocated_bytes=row['peak_cuda_allocated_bytes'],
            peak_cuda_reserved_bytes=row['peak_cuda_reserved_bytes'],visits=sum(b['nodes'] for b in p['contours']),
            contours_completed=[b['bound'] for b in negative])
        if prior:
            for mode in ('hybrid_fixed','beam1024','beam8192'):
                q=read(prior/(label+'_'+mode+'.json'))
                if q['state']!=raw.hex():raise ValueError('historical state mismatch')
                if q['solution'] is not None:verify(raw,q['solution'])
                v[mode+'_old']=q['upper']
        out.append(v)
    return dict(rows=out,historical_superflip=historical,
        projection_source='https://www.cube20.org/',model_run=read(run/'run.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--prior',type=Path)
    a=p.parse_args();result=compute(a.run,a.prior);(a.run/'comparisons.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Fresh native optimal',sum(r['native_optimal'] for r in result['rows']),'of 19;',
          'fresh projection-certified 20-move Superflip solutions',sum(r['projection_certified_fresh_20'] for r in result['rows']),'of 4.')
