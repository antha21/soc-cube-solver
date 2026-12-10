"""Read and hash the existing production caches. This command never invokes builders."""
import argparse
from pathlib import Path
from exact import BASE,CHECKPOINT,HASHES,digest
from perimeter import PINS
from v3_core import FILTERS

def verify_cache(balls,filters,pdb,weights):
    files={Path(balls)/'B7.bin':PINS['7'],Path(filters)/'F8.bin':FILTERS['8'],
           Path(weights):CHECKPOINT}
    files.update({Path(pdb)/(key+'.pdb'):value for key,value in HASHES.items()})
    for path,expected in files.items():
        if not path.is_file():raise FileNotFoundError(f'Point the runner at your existing cache: {path}')
        if digest(path)!=expected:raise ValueError(f'SHA-256 mismatch: {path}')
        print(expected,path.name)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--ball-dir',type=Path,default=BASE/'balls')
    ap.add_argument('--boundary-dir',type=Path,default=BASE/'boundary-cache')
    a=ap.parse_args();verify_cache(a.ball_dir,a.boundary_dir,BASE/'pdb-v2',BASE/'deepcube_soc_checkpoint.pt')
