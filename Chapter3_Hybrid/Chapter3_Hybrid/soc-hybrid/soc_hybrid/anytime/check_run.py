"""Validate case coverage, all paths, and certificates of a published matrix run."""
import argparse,json
from pathlib import Path
from exact import BASE,Core,digest
from check_certificate import check
from states import verify
def main():
    a=argparse.ArgumentParser();a.add_argument('run',type=Path);a.add_argument('--cases',type=Path,default=BASE/'cases.json');a.add_argument('--pdb',default=str(BASE/'pdb-v2'));a.add_argument('--skip-partial',action='store_true');a.add_argument('--ball-dir',default=str(BASE/'balls'));a.add_argument('--boundary-dir',default=str(BASE/'boundary-cache'));a.add_argument('--allow-errors',action='store_true');o=a.parse_args()
    spec=json.loads((o.run/'protocol.json').read_text());cases={r['id']:r for r in json.loads(o.cases.read_text())}
    if digest(o.cases)!=spec['case_sha256']:raise ValueError('evaluation states changed')
    cores={};n=0;errors=0
    for label in spec['cases']:
        for mode in spec['modes']:
            row=json.loads((o.run/(label+'_'+mode+'.json')).read_text())
            if row['state']!=cases[label]['state'] or row['mode']!=mode :raise ValueError((label,mode))
            if 'error' in row:
                if not o.allow_errors or row.get('optimal') or row.get('lower',0)>0:raise ValueError((label,mode,'error'))
                word=row.get('solution')
                if word is not None:verify(bytes.fromhex(row['state']),word)
                if row.get('upper')!=(len(word) if word is not None else None):raise ValueError('unverified timeout incumbent')
                n+=1;errors+=1;continue
            if mode in ('hybrid_v2','hybrid_v3','hybrid_v4'):
                from perimeter import PerimeterCore
                radius=spec['config']['ball_radius'];key=(mode,radius)
                if mode=='hybrid_v4' and key not in cores:
                    from v4_core import V4Core
                    cores[key]=V4Core(o.pdb,o.ball_dir,radius,spec['config']['omp_threads'],o.boundary_dir)
                if mode=='hybrid_v3' and key not in cores:
                    from v3_core import V3Core
                    cores[key]=V3Core(o.pdb,o.ball_dir,radius,spec['config']['omp_threads'],o.boundary_dir,tt_mib=spec['config']['tt_mib'])
                if key not in cores:cores[key]=PerimeterCore(o.pdb,o.ball_dir,radius,spec['config']['omp_threads'])
                proofs=([part['certificate'] for part in row['proof']['segments']] if mode=='hybrid_v4' else [row['proof']])
                if any(p['perimeter']['threads']!=spec['config']['omp_threads'] for p in proofs):raise ValueError('thread configuration')
            else:
                key=('serial',)
                if key not in cores:cores[key]=Core(o.pdb)
            check(cores[key],row,not o.skip_partial)
            sol=row['solution']
            if row['upper']!=(len(sol) if sol is not None else None):raise ValueError('length')
            if any(row[k]!=(sol is not None) for k in ('verified_cubies','verified_stickers')):raise ValueError('replay flags')
            if mode in ('hybrid_v2','hybrid_v3','hybrid_v4'):
                journal=o.run/(label+'_'+mode+'.jsonl')
                if sol is not None and not journal.is_file():raise ValueError('missing incumbent journal')
                for line in journal.read_text().splitlines() if journal.exists() else ():
                    e=json.loads(line)
                    if e['event']=='verified_incumbent':
                        verify(bytes.fromhex(row['state']),e['solution'])
            
            if any(row[k]<0 for k in ('peak_rss_bytes','peak_cuda_allocated_bytes','peak_cuda_reserved_bytes','search_seconds')):raise ValueError('invalid resources')
            n+=1
    for core in cores.values():core.close()
    print(f'PASS: checked {n} state-matched rows, including {errors} recorded worker errors.')
if __name__=='__main__':main()
