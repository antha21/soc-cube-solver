"""Refresh paper sources from state-matched measured rows. An absent V4 run stays pending."""
import argparse,json,os,statistics,tempfile
from pathlib import Path
from v4_evidence import BASE,WINDOWS_V3,PAIRED,STATES,DEPTHS,study,audit_v3
from stats_v4 import analyze,save
from report_tables_v3 import fields,tab,END,num

def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf8') as stream:stream.write(value+'\n')
        os.replace(tmp,path)
    finally:Path(tmp).unlink(missing_ok=True)

def grid(headers,rows,alignment):
    return '\n'.join([r'\begin{center}\footnotesize\setlength{\tabcolsep}{3pt}\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+alignment+r'@{}}\toprule',
        ' & '.join(headers)+' '+END,r'\midrule',*[' & '.join(map(str,row))+' '+END for row in rows],r'\bottomrule\end{tabular*}\end{center}'])

def primary(data,names):
    output=[]
    for name in names:
        group=data['primary'][name]
        output.append(r'\subsection*{'+name+'}')
        if not group['all']['observed']:
            output.append('Awaiting the 39-state Windows V4 run.');continue
        body=[]
        for key in [str(x) for x in DEPTHS]+['all']:
            r=group[key]
            if key=='all':
                if r['observed']!=35:continue
                body.append(r'\midrule')
            f=fields(r);f[3]=num(r['mean_search_s'],3)
            body.append(' & '.join(['All 35' if key=='all' else key,*f])+' '+END)
        output.append(tab(body).replace('Dataset &',r'$K$ &',1))
    return '\n'.join(output)

def pvalue(p):return '--' if p is None else f'{p:.4g}'

def make(run=None,controls=None,root=BASE):
    root=Path(root);out=root/'validation/v4/tables'
    audit=audit_v3();data=study(run);stats=analyze(data,run,controls)
    save(stats,run if run else root/'validation/v4')
    if run:put(Path(run)/'comparisons_v4.json',json.dumps(data,indent=2))
    put(out/'historical.tex',primary(data,['I Dual','II Beam','III Fixed']))
    put(out/'hybrids.tex',primary(data,['III Beam8192','III V2','III V3']))
    put(out/'current.tex',primary(data,['III V4']))
    v=data['primary']['III V3']['all'];four=data['primary']['III V4']['all']
    win='Windows V3 solved 35 of 35 paired states and certified '+str(v['certified'])+' within its timed run.'
    if run:
        msg=(f"Windows V4 solved {four['solved']}/35 and certified {four['certified']}/35 "
             f"({100*four['certified']/35:.1f}\\%). There were {four['errors']} worker errors. "
             f"Mean returned length was {num(four['mean_length'])} moves and total observed process time was {num(four['total_process_s'])} seconds.")
    else:
        msg='The Windows V4 comparison is pending. Its targets are 25, 26 and 27 native certificates out of 35. The first count meeting 75\\% is 27.'
    put(root/'results_text.tex',win+' '+msg)
    sftables=[]
    for i in range(4):
        k='sf'+str(i);lines=[]
        for name in ('I Dual','II Beam','III Fixed','III Beam8192','III V2','III V3','III V4','Exact witness'):
            r=data['rows'][name].get(k)
            if r is None:
                if name=='III V4':lines.append([name,'pending','--','--','--','--','--'])
                continue
            if name=='Exact witness':lo=20
            elif name in ('III V3','III V4'):lo=r.get('lower')
            elif name.startswith('III'):
                mode={'III Fixed':'hybrid_fixed','III Beam8192':'beam8192','III V2':'hybrid_v2'}[name]
                folder='rtx3070_v2_20261121-180147' if name=='III V2' else '20261119-151238'
                lo=json.loads((BASE/'runs'/folder/f'{k}_{mode}.json').read_text())['lower']
            else:lo=None
            length=r.get('length');bounds=f"{lo if lo is not None else '--'}/{length if length is not None else '--'}"
            nodes=r.get('nodes');alloc=r.get('alloc');reserve=r.get('reserve')
            lines.append([name,bounds,num(r.get('search')),num(r.get('process')),
                          num(nodes/1e6 if nodes is not None else None,2),num(r.get('rss'),1),
                          '--' if alloc is None else num(alloc,1)+'/'+num(reserve,1)])
        sftables.append(r'\subsection*{Marked residue $'+str(i)+'$}'+grid(['Method','$L/U$','Search s','Process s','Visits M','RSS MiB','CUDA A/R MiB'],lines,'lrrrrrr'))
    put(out/'superflip.tex','\n'.join(sftables))
    rows=[]
    for r in stats['tests']:
        ci=r['ci95'];interval='--' if ci is None else f"[{ci[0]:.3f}, {ci[1]:.3f}]"
        rows.append([r['comparison'],r['endpoint'],str(r['n']),num(r['mean_difference'],3),interval,
                     pvalue(r['wilcoxon_exact']),pvalue(r['permutation_mc'])])
    put(out/'statistics.tex',r'\subsection*{'+stats['target']+' minus each comparator}'+grid(
        ['Comparator','Outcome','Pairs','Mean diff.','Bootstrap 95\\% CI','$p_W$','$p_P$'],rows,'llrrrrr'))
    history=[[r['previous'],r['current'],r['matched'],r['certified_before'],r['certified_after'],
              num(r['length_difference'],3),num(r['search_difference'],3)] for r in stats['version_sequence']]
    put(out/'sequence.tex',grid(['Earlier','Later','Shared','Cert. before','Cert. after','$\\Delta$ moves','$\\Delta$ search s'],history,'llrrrrr'))
    lookup={(r['profile'],r['endpoint']):r for r in stats['component_comparisons']}
    labels={'no_prepass':'Disable exact pre-pass','tt512':'512 MiB table','forward_tree':'Forward proof tree',
            'fp32':'FP32 inference','no_beam_join':'Disable beam--ball join','no_boundary':'Disable boundary filter',
            'forward_beam':'Forward beam only','wide_8192':'Width 8,192'}
    rows=[]
    for profile,label in labels.items():
        length=lookup.get((profile,'length'));secs=lookup.get((profile,'search'))
        rows.append([label,str(length['n']) if length else '--',num(length['mean_difference'],3) if length else '--',
                     num(secs['mean_difference'],3) if secs else '--','measured' if length else 'pending'])
    put(out/'controls.tex',grid(['One change from V4','Length pairs','$\\Delta$ moves','$\\Delta$ search s','Status'],rows,'lrrrl'))
    groups={}
    for name,r in audit['diameter'].items():groups.setdefault(name.rsplit('_',1)[0],[]).append(r)
    dx=[[k.replace('_',r'\_'),len(rr),sum(r['outcome']=='found' for r in rr),sum(r['outcome']=='exhausted' for r in rr),
         sum(r['outcome']=='interrupted' for r in rr),num(sum(r['visits'] for r in rr)/1e9,3)] for k,rr in sorted(groups.items())]
    put(out/'diameter.tex',grid(['Projection','Lifts','Found','Excluded','Interrupted','Visits B'],dx,'lrrrrr'))
    if run:
        stage=[]
        for k in DEPTHS:
            ids=[i for i in PAIRED if STATES[i]['k']==k]
            rr=[json.loads((Path(run)/f'{i}_hybrid_v4.json').read_text()) for i in ids]
            rr=[r for r in rr if not r.get('error')]
            means=[num(statistics.mean(r[f] for r in rr),3) if rr else '--' for f in ('initialization_seconds','prepass_seconds','beam_seconds','proof_stage_seconds')]
            stage.append([k,len(rr),sum(r['backend']=='native' for r in rr),*means])
        put(out/'stages.tex',grid(['$K$','Valid','GPU bypass','Init s','Pre-pass s','Beam stage s','Main proof s'],stage,'rrrrrrr'))
    else:put(out/'stages.tex','Stage timings will populate from the measured Windows V4 trials.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path);p.add_argument('--controls',type=Path)
    p.add_argument('--root',type=Path,default=BASE);a=p.parse_args();make(a.run,a.controls,a.root)
