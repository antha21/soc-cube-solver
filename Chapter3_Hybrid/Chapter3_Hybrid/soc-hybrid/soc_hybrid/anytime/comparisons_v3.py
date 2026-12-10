"""Produce side-by-side primary and separate Superflip tables from original row records."""
import argparse,json,statistics
from pathlib import Path
from exact import BASE
from states import verify
DEPTHS=(4,8,12,14,16,18,20)
def read(path):return json.loads(path.read_text())
def aggregate(rows,expected):
    done=[r for r in rows if not r.get('error')];solutions=[r['length'] for r in rows if r.get('length') is not None]
    def metric(key,fn):
        values=[r.get(key) for r in rows]
        return fn(values) if values and all(x is not None for x in values) else None
    return dict(expected=expected,observed=len(rows),errors=len(rows)-len(done),solved=len(solutions),
        certified=sum(bool(r.get('optimal')) for r in done),mean_length=statistics.mean(solutions) if solutions else None,
        mean_search_s=metric('search',statistics.mean),total_process_s=metric('process',sum),ida_visits=metric('nodes',sum),
        peak_rss_mib=metric('rss',max),peak_allocated_mib=metric('alloc',max),peak_reserved_mib=metric('reserve',max))
def common(r):
    from v4_core import contours
    p=r.get('proof') or {};mb=2**20
    def mem(key):return r[key]/mb if key in r else None
    return dict(length=r.get('upper'),optimal=r.get('optimal',False),error=r.get('error'),search=r.get('search_seconds'),
        process=r.get('process_seconds'),nodes=sum(b['nodes'] for b in contours(p)) if p else None,
        rss=mem('peak_rss_bytes'),alloc=mem('peak_cuda_allocated_bytes'),reserve=mem('peak_cuda_reserved_bytes'))
def rows_at(directory,mode,states):
    result={}
    if directory:
        for k,raw in states.items():
            f=Path(directory)/f'{k}_{mode}.json'
            if f.is_file():
                r=read(f)
                if r['state']!=raw or r['mode']!=mode or r['id']!=k:raise ValueError(f'state mismatch in {f}')
                if r.get('solution') is not None:verify(bytes.fromhex(raw),r['solution'])
                result[k]=common(r)
    return result
def compare(directory=None):
    cases=read(BASE/'cases.json');states={r['id']:r['state'] for r in cases}
    ch2={r['case_id']:r for r in read(BASE/'evidence/chapter2_paired.json')['rows'] if r['regime']=='time'}
    ch1={r['scramble']:r for r in read(BASE/'evidence/chapter1_60s_benchmark.json')['rows'] if r['dual']}
    groups={'I Dual':{},'II Beam':{}}
    for k,r in ch2.items():
        origin=ch1[r['scramble']]
        groups['I Dual'][k]=dict(length=len(origin['moves']) if origin['optimal'] else None,optimal=origin['optimal'],search=origin['elapsed_seconds'],nodes=origin['nodes'])
        groups['II Beam'][k]=common(dict(r,upper=r.get('solution_length'),search_seconds=r['search_wall_seconds'],process_seconds=r['process_wall_seconds']))
    witness=read(BASE/'evidence/superflip_witness.json')
    a=witness['chapter1_dual_ida_10m'];b=witness['chapter2_adi_beam']
    groups['I Dual']['sf0']=dict(length=None,optimal=False,search=a['elapsed_seconds'],nodes=a['nodes'])
    groups['II Beam']['sf0']=dict(length=b['solution_length'],optimal=False,search=b['search_wall_seconds'])
    verify(bytes.fromhex(states['sf0']),b['solution'])
    for name,mode in [('III Fixed','hybrid_fixed'),('III Beam8192','beam8192')]:
        groups[name]=rows_at(BASE/'runs/20261119-151238',mode,states)
    groups['III V2']=rows_at(BASE/'runs/rtx3070_v2_20261121-180147','hybrid_v2',states)
    groups['III V3']=rows_at(directory,'hybrid_v3',states)
    sf=read(BASE/'results/superflip_certificates.json')
    for k,r in sf.items():
        assert len(r['solution'])==20 and r['state']==states['sf'+k] and verify(bytes.fromhex(r['state']),r['solution'])
    groups['Exact witness']={'sf'+k:dict(length=20,optimal=True) for k in sf}
    primary={};special={}
    for name,rows in groups.items():
        if name!='Exact witness':
            primary[name]={str(d):aggregate([rows[r['id']] for r in cases if r.get('k')==d and r['id'] in rows],5) for d in DEPTHS}
            primary[name]['all']=aggregate([r for k,r in rows.items() if k.startswith('chapter1_')],35)
        special[name]={k:aggregate([rows[k]] if k in rows else [],1) for k in states if k.startswith('sf')}
    return dict(primary=primary,superflip=special,rows=groups,unit='MiB = 1048576 bytes',
        protocol='Missing rows remain unobserved. Length conditional on solve. Search averages and process sums include observed failures; missing telemetry is null. All primary denominators fixed at 35; Superflips excluded.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);o=p.parse_args()
    (o.run/'comparisons_v3.json').write_text(json.dumps(compare(o.run),indent=2)+'\n')
