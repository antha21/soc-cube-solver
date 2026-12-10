"""Reconstruct study tables from state-matched trial rows and the locked case roster."""
import hashlib
import json
from pathlib import Path
from comparisons_v3 import BASE,DEPTHS,aggregate,common,compare,read
from exact import digest
from states import verify
from v4_args import settings
from v4_core import contours

WINDOWS_V3=BASE/'runs/rtx3070_v3_20261130-234237'
ROSTER=read(BASE/'cases.json')
STATES={r['id']:r for r in ROSTER}
PAIRED=[r['id'] for r in ROSTER if r['id'].startswith('chapter1_')]

def audit_v3():
    manifest=read(WINDOWS_V3/'SHA256.json')
    members={p.relative_to(WINDOWS_V3).as_posix() for p in WINDOWS_V3.rglob('*') if p.is_file() and p.name!='SHA256.json'}
    if set(manifest)!=members or any(digest(WINDOWS_V3/k)!=v for k,v in manifest.items()):
        raise ValueError('Windows V3 manifest mismatch')
    protocol=read(WINDOWS_V3/'protocol.json')
    if set(protocol['cases'])!=set(STATES) or digest(BASE/'cases.json')!=protocol['case_sha256']:
        raise ValueError('Windows V3 case identities')
    for k in STATES:
        row=read(WINDOWS_V3/f'{k}_hybrid_v3.json')
        raw=bytes.fromhex(STATES[k]['state'])
        if row['state']!=raw.hex() or row['upper']!=len(row['solution']) or row['optimal']!=(row['lower']==row['upper']):
            raise ValueError('inconsistent Windows V3 row')
        verify(raw,row['solution'])
        for event in (WINDOWS_V3/f'{k}_hybrid_v3.jsonl').read_text().splitlines():
            record=json.loads(event)
            if record['event']=='verified_incumbent':verify(raw,record['solution'])
    outcomes={}
    for f in sorted((WINDOWS_V3/'diameter').glob('*.json')):
        r=read(f);plain={k:v for k,v in r.items() if k!='sha256'}
        packed=json.dumps(plain,sort_keys=True,separators=(',',':')).encode()
        b=r['contour']
        if hashlib.sha256(packed).hexdigest()!=r['sha256'] or b['bound']!=20:
            raise ValueError('contour-20 record mismatch')
        if b.get('solution') is not None:verify(bytes.fromhex(r['state']),b['solution'])
        outcomes[f.stem]=dict(outcome=b['outcome'],visits=b['nodes'])
    data=compare(WINDOWS_V3)
    if data['primary']!=read(WINDOWS_V3/'comparisons_v3.json')['primary']:
        raise ValueError('recomputed primary table differs')
    return dict(manifest_files=len(manifest),verified_rows=len(STATES),primary=data['primary']['III V3']['all'],diameter=outcomes)

def load_v4(run,profile='full'):
    run=Path(run)
    p=read(run/'protocol.json');cfg=p['config']
    if (p['modes']!=['hybrid_v4'] or len(p['cases'])!=39 or set(p['cases'])!=set(STATES)
        or p['case_sha256']!=digest(BASE/'cases.json') or cfg['device']!='cuda' or cfg['seconds']!=60
        or cfg['omp_threads']!=8 or cfg.get('v4_profile','full')!=profile):
        raise ValueError('report requires the declared 39-case Windows CUDA V4 protocol')
    if not str(p['host']).lower().startswith('windows'):
        raise ValueError('report requires Windows measurements')
    ref=settings(dict(v4_profile=profile))
    if settings(cfg)!=ref or cfg['ball_radius']!=7:
        raise ValueError('nonstandard study configuration')
    rows={}
    for k,spec in STATES.items():
        r=read(run/f'{k}_hybrid_v4.json')
        if r['id']!=k or r['state']!=spec['state'] or r['mode']!='hybrid_v4' or r['k']!=spec.get('k'):
            raise ValueError(f'row identity differs for {k}')
        word=r.get('solution')
        if word is not None:verify(bytes.fromhex(r['state']),word)
        if r.get('upper')!=(None if word is None else len(word)):raise ValueError('invalid length')
        if r.get('error') and (r.get('optimal') or r.get('lower',0)>0):raise ValueError('error reported a certificate')
        if not r.get('error'):
            if (r['profile']!=profile or r['effective']!=ref or r['proof']['format']!='SOC-anytime-v4'
                or r['optimal']!=(r['upper'] is not None and r['lower']==r['upper'])):raise ValueError('bad V4 record')
            expected_backend='cuda-fp16' if ref['fp16'] else 'cuda-fp32'
            if r['backend'] not in ('native',expected_backend) or r['device']!='cuda':raise ValueError('unexpected benchmark backend')
            if r['backend']=='native' and (r['network_evaluations'] or r['checkpoint_sha256'] is not None):raise ValueError('inconsistent CUDA bypass')
            if r['backend']!= 'native' and 'RTX 3070' not in r['hardware']:raise ValueError('wrong study GPU')
        rows[k]=dict(common(r),lower=r.get('lower'),process_over_cap=r['process_seconds']>60)
    return rows

def study(run=None):
    data=compare(WINDOWS_V3)
    for k in STATES:
        data['rows']['III V3'][k]['lower']=read(WINDOWS_V3/f'{k}_hybrid_v3.json')['lower']
    rows=load_v4(run) if run else {}
    data['rows']['III V4']=rows
    data['primary']['III V4']={str(d):aggregate([rows[k] for k in PAIRED if k in rows and STATES[k]['k']==d],5) for d in DEPTHS}
    data['primary']['III V4']['all']=aggregate([rows[k] for k in PAIRED if k in rows],35)
    data['superflip']['III V4']={f'sf{i}':aggregate([rows[f'sf{i}']] if rows else [],1) for i in range(4)}
    data['v4_status']='measured' if rows else 'awaiting workstation run'
    return data

if __name__=='__main__':
    print(json.dumps(audit_v3(),indent=2))
