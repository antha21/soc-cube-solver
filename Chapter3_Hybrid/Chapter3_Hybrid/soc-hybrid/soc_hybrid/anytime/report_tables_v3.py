"""Generate the manuscript tables from immutable inputs and one explicitly identified run."""
import argparse,json
from pathlib import Path
from comparisons_v3 import BASE,compare,DEPTHS
END=r'\\'
def num(x,d=2):
    if x is None:return '--'
    if isinstance(x,int) and d==0:return str(x)
    if x!=0 and abs(x)<.01:return f'{x:.4f}'
    return f'{x:.{d}f}'
def counts(r,field):
    return f"{r[field]}/{r['expected']}" if r['observed']==r['expected'] else '--'
def fields(r):
    return [counts(r,'solved'),counts(r,'certified'),num(r['mean_length']),num(r['mean_search_s']),num(r['total_process_s']),
            num(r['ida_visits']/1e6 if r['ida_visits'] is not None else None,3),num(r['peak_rss_mib'],1),
            num(r['peak_allocated_mib'],1)+'/'+num(r['peak_reserved_mib'],1) if r['peak_allocated_mib'] is not None else '--']
def tab(lines):
    return '\n'.join([r'\begin{center}\scriptsize\setlength{\tabcolsep}{3.1pt}\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}\toprule',
        'Dataset & Solved & Cert. & Length & Search s & Process s & Visits M & RSS MiB & CUDA A/R MiB '+END,r'\midrule',*lines,r'\bottomrule\end{tabular*}\end{center}'])
def line(k,r):return ' & '.join([k,*fields(r)])+' '+END
def write(run,out):
    data=compare(run);out.mkdir(parents=True,exist_ok=True)
    for page,models in [('historical',['I Dual','II Beam','III Fixed']),('upgrade',['III Beam8192','III V2','III V3'])]:
        content=[]
        for name in models:
            rs=data['primary'][name];lines=[line(str(d),rs[str(d)]) for d in DEPTHS]
            if rs['all']['observed']==35:lines.extend([r'\midrule',line('All 35',rs['all'])])
            else:lines.append(r'\multicolumn{9}{l}{Observed '+str(rs['all']['observed'])+r' of 35 paired states.} '+END)
            content.append(r'\subsection*{'+name+'}'+tab(lines))
        (out/(page+'.tex')).write_text('\n'.join(content))
    sf=[]
    for k in range(4):
        sf.append(r'\subsection*{Marked center residue $'+str(k)+'$}')
        lines=[]
        for name in ('I Dual','II Beam','III Fixed','III Beam8192','III V2','III V3','Exact witness'):
            r=data['superflip'][name]['sf'+str(k)]
            if r['observed']:lines.append(line(name,r))
        sf.append(tab(lines))
    (out/'superflip.tex').write_text('\n'.join(sf))
    records=[]
    for group in ('v3_diameter_cpu','v3_asymmetric_cpu'):
        for path in sorted((BASE/'runs'/group).glob('*.json')):
            r=json.loads(path.read_text());b=r['contour'];records.append((r['candidate'],r['u'],b['outcome'],b['nodes']))
    names=sorted({r[0] for r in records})
    lines=[r'\begin{center}\small\begin{tabular}{lrrrr}\toprule Projected position & Lifts & Exhausted & Found & Visits (millions)\\\midrule']
    for name in names:
        g=[r for r in records if r[0]==name];lines.append(name.replace('_',r'\_')+' & '+' & '.join([str(len(g)),str(sum(r[2]=='exhausted' for r in g)),str(sum(r[2]=='found' for r in g)),f'{sum(r[3] for r in g)/1e6:.2f}'])+' '+END)
    lines.append(r'\bottomrule\end{tabular}\end{center}')
    (out/'exclusions.tex').write_text('\n'.join(lines))
    rr=[]
    for i in range(4):
        f=BASE/'runs/v3_transport_cpu'/('sf'+str(i)+'.json')
        if f.exists():
            r=json.loads(f.read_text());rr.append(' & '.join([str(i),str(r['length']),num(r['search_seconds']),num(r['process_seconds']),str(r['transport']['attempted_lifts'])])+' '+END)
    (out/'transport.tex').write_text('\n'.join([r'\begin{center}\small\begin{tabular}{rrrrr}\toprule Residue & Length & Search s & Process s & Other lifts tried\\\midrule',*rr,r'\bottomrule\end{tabular}\end{center}']))
    v=data['primary']['III V3']['all']
    (out/'headline.tex').write_text(f"The V3 CPU reference covers {v['observed']} of 35 paired states, solves {v['solved']}, and certifies {v['certified']}.")
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);ap.add_argument('--out',type=Path,default=BASE/'validation/v3/tables')
    a=ap.parse_args();write(a.run,a.out)
