"""Deterministically replay a C++ proof transcript without the neural model."""
import argparse,json
from exact import *
from states import decode,verify
COUNTERS=('nodes','pdb_cut','tt_cut','canonical_cut','expanded','leaf','trace')
def check(core,row,check_partial=True,independent=False,*,prior_lower=None):
    raw=bytes.fromhex(row['state']);decode(raw)
    p=row.get('proof')
    if p and p.get('format')=='SOC-anytime-v4':
        from v4_check import check_stages
        return check_stages(core,row,check_partial,independent)
    if not p:
        if row.get('optimal') or row.get('lower',0)>0:raise ValueError('missing proof')
        if row.get('solution') is not None:verify(raw,row['solution'])
        return
    if p['pdb_sha256']!=HASHES:raise ValueError('PDB mismatch')
    v2='perimeter' in p
    if v2:
        if not hasattr(core,'perimeter') or any(p['perimeter'].get(k)!=core.perimeter[k] for k in ('format','radius','sha256')):
            raise ValueError('goal ball identity mismatch')
        if p['perimeter']['format'] in ('SOC-V3-prefix2','SOC-V4-prefix2') and any(p['perimeter'].get(k)!=core.perimeter[k] for k in ('boundary_sha256','tt_mib')):raise ValueError('V3 boundary or TT identity')
    elif hasattr(core,'perimeter'):
        raise ValueError('serial certificate requires serial core')
    n=len(p['root_probes'])
    if n not in (1,4) or core.bounds(raw,n==4)!=p['root_probes']:raise ValueError('root probes')
    lower=max(map(max,p['root_probes'])) if p.get('root_in_time',True) else 0;inc=p['initial_incumbent']
    if prior_lower!=p.get('continued_lower'):raise ValueError('unverified starting lower bound')
    if prior_lower is not None:lower=max(prior_lower,lower)
    if inc is not None:
        verify(raw,inc)
        if len(inc)<lower:raise ValueError('inconsistent certified lower bound')
    orders=bytes.fromhex(p['orders_hex']);stopped=False
    for b in p['contours']:
        if b['bound']!=lower or stopped or (inc is not None and len(inc)<=lower):raise ValueError('invalid contour sequence')
        if b['outcome']!='interrupted' or check_partial:
            if v2:
                from perimeter import COUNTS
                if core.perimeter['format'] in ('SOC-V3-prefix2','SOC-V4-prefix2'):
                    from v3_core import FIELDS as COUNTS
                caps=[j['nodes'] for j in b['branches']]
                local=core.search(raw,lower,86400.,b['nodes'],p['tt_slots'],orders,caps)
                fields=('outcome','solution','branches',*(k for k in COUNTS if k!='trace'))
            else:
                local=core.search(raw,lower,86400.,b['nodes'],p['tt_slots'],orders)
                fields=('outcome','solution',*COUNTERS)
            for k in fields:
                if local[k]!=b[k]:raise ValueError(f'contour {lower} field {k} differs')
        credit=b.get('credited',b['outcome']!='interrupted')
        if credit and b['outcome']=='interrupted':raise ValueError('partial credited as completed')
        if b['outcome']=='found':verify(raw,b['solution'])
        if not credit:stopped=True
        elif b['outcome']=='exhausted':
            lower+=1
        elif b['outcome']=='found':
            inc=b['solution'];stopped=True
            if len(inc)!=lower:raise ValueError('goal length')
        else:raise ValueError('invalid outcome')
    upper=None if inc is None else len(inc)
    if (lower,inc,upper,inc is not None and upper==lower)!=(p['lower'],p['solution'],p['upper'],p['optimal']):
        raise ValueError('invalid final interval')
    if any(k in row and row[k]!=p[k] for k in ('lower','upper','solution','optimal')):raise ValueError('outer result differs')
    if independent and lower>max(map(max,p['root_probes'])):
        # Recheck the strongest exclusion with the native canonical DFS, no TT or
        # neural ordering. The PDB-only root already establishes smaller bounds.
        if v2:
            from perimeter import PerimeterCore
            # A different traversal uses the original serial PDB engine, without any ball.
            alt=Core(core.pdb_directory)
            try:separate=alt.search(raw,lower-1,86400.,2**64-1,0,b'')
            finally:alt.close()
        else:separate=core.search(raw,lower-1,86400.,2**64-1,0,b'')
        if separate['outcome']!='exhausted':raise ValueError('second traversal did not confirm certificate')
        return separate
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--pdb',default=str(BASE/'pdb-v2'));a.add_argument('files',nargs='+',type=Path)
    a.add_argument('--ball-dir',default=str(BASE/'balls'));a.add_argument('--skip-partial',action='store_true');a.add_argument('--second-traversal',action='store_true');a.add_argument('--boundary-dir',default=str(BASE/'boundary-cache'));args=a.parse_args()
    for file in args.files:
        row=json.loads(file.read_text());p=row.get('proof') or {}
        if p.get('format')=='SOC-anytime-v4':
            from v4_core import V4Core
            radius=p['segments'][0]['certificate']['perimeter']['radius']
            core=V4Core(args.pdb,args.ball_dir,radius,1,args.boundary_dir)
        elif 'perimeter' in p:
            from perimeter import PerimeterCore
            if p['perimeter']['format'] in ('SOC-V3-prefix2','SOC-V4-prefix2'):
                from v3_core import V3Core
                core=V3Core(args.pdb,args.ball_dir,p['perimeter']['radius'],1,tt_mib=p['perimeter']['tt_mib'])
            else:core=PerimeterCore(args.pdb,args.ball_dir,p['perimeter']['radius'],1)
        else:core=Core(args.pdb)
        try:check(core,row,not args.skip_partial,args.second_traversal);print('PASS',file)
        finally:core.close()
