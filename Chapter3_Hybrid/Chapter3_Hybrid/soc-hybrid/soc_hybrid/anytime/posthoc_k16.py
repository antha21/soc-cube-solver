"""Join previously recorded exclusions and positive witnesses after all blind trials end."""
import argparse
import json
from pathlib import Path
from exact import BASE,digest
from states import verify

def inspect():
    specs=json.loads((BASE/'evidence/chapter2_paired.cases.json').read_text())
    rows=[]
    for spec in (r for r in specs if r['k']==16):
        label=spec['case_id']
        path=BASE/'runs/v3_cpu_reference'/f'{label}_hybrid_v3.json'
        row=json.loads(path.read_text())
        raw=bytes.fromhex(row['state'])
        exhausted=[c['bound'] for c in row['proof']['contours'] if c['credited'] and c['outcome']=='exhausted']
        if row['lower']!=16 or 15 not in exhausted:raise ValueError('missing completed contour 15')
        words=[]
        for run in ('20261119-151238','rtx3070_v2_20261121-180147'):
            for f in sorted((BASE/'runs'/run).glob(f'{label}_*.json')):
                prior=json.loads(f.read_text())
                if prior['state']!=row['state']:raise ValueError('state mismatch')
                if prior.get('upper')==16:
                    verify(raw,prior['solution'])
                    words.append(dict(source=f.relative_to(BASE).as_posix(),source_sha256=digest(f),solution=prior['solution']))
        inverse=[m[0]+{'':"'",'2':'2',"'":''}[m[1:]] for m in reversed(spec['scramble'].split())]
        if len(inverse)!=16 or not verify(raw,inverse):raise ValueError('construction witness')
        rows.append(dict(id=label,state=row['state'],exact_distance=16,exclusion_path=path.relative_to(BASE).as_posix(),
                         exclusion_sha256=digest(path),state_only_prior_solutions=words,offline_inverse_construction=inverse))
    if len(rows)!=5:raise ValueError('expected five paired K=16 cases')
    return rows

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--write',type=Path);a=ap.parse_args();r=inspect()
    if a.write:a.write.write_text(json.dumps(r,indent=2)+'\n')
    print('K=16 exact distances established offline:',len(r),'with an archived state-only solver witness:',sum(bool(x['state_only_prior_solutions']) for x in r))
