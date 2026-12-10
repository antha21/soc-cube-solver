"""Targeted bound-20 attempts using a published ordinary-cube lower bound.

No reference word is passed to the DFS. A single exhaustion at bound 20 would
exclude *all* lengths <=20, regardless of the literature-based starting point.
"""
import json,time,sys,argparse,platform
from exact import *
from states import *
def targets():
    sf=SOCCube();sf.edge_flip[:]=1
    # Cube20 authors' hardest example, https://cube20.org/ ; physical clockwise
    # is the opposite signed rotation to env-v2. Flip turns, keep their order.
    public="F U' F2 D' B U R' F' L D' R' U' L U B' D2 R' F U2 D2".split()
    translated=[m[0]+{'':"'","'":'','2':'2'}[m[1:]] for m in public]
    base=SOCCube().apply_moves(translated)
    imported=base.copy();imported.u_center=(imported.u_center+1)%4
    assert pack(base)[:-1]==pack(imported)[:-1] and pack(base)!=pack(imported)
    return [('sf0',pack(sf)),('published_hard_lift',pack(imported))]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pdb',required=True);ap.add_argument('--seconds',type=float,default=60);a=ap.parse_args()
    core=Core(a.pdb)
    for label,raw in targets():
        # Stage-II-only probe. Its record cannot enter the blind benchmark.
        t=time.perf_counter()
        root=core.bounds(raw,True)
        b=core.search(raw,20,max(0.,a.seconds-(time.perf_counter()-t)),500000000,65536,b'')
        if b['solution'] is not None:verify(raw,b['solution'])
        import psutil
        mem=psutil.Process().memory_info()
        if hasattr(mem,'peak_wset'):rss=mem.peak_wset
        else:
            import resource
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
        row=dict(case=label,state=raw.hex(),pdb_sha256=HASHES,native_sha256=core.binary_sha,
            root_probes=root,external_projection_lower=20,reference='https://cube20.org/',contour=b,
            upper_at_start=23 if label=='sf0' else None,search_seconds=time.perf_counter()-t,
            peak_rss_bytes=int(rss),peak_cuda_allocated_bytes=0,peak_cuda_reserved_bytes=0)
        (BASE/'results'/('direct20_'+label+'.json')).write_text(json.dumps(row,indent=2))
if __name__=='__main__':main()
