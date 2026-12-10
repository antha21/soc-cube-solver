"""Check positive witnesses independently using only the Python standard library."""
import json
from pathlib import Path
from verify_diameter30 import replay,require
ROOT=Path(__file__).resolve().parent
def main():
    data=json.loads((ROOT/'validation/v3/fibers8.json').read_text())
    full=[]
    for example in data:
        projections=set();res=set()
        for key,moves in example['solutions'].items():
            require(len(moves)<=8,'word too long')
            g,delta=replay(moves);projections.add(g);res.add(int(key))
            require((int(key)+delta)%4==0,'arrow does not solve')
        require(len(projections)==1 and len(res)==example['multiplicity'],'witness mismatch')
        if res==set(range(4)):full.append(example)
    require(len(full)>=1,'missing saturated fiber')
    print('PASS: four independently replayed marked lifts of one ordinary position within eight turns.')
    print('Given ordinary HTM diameter 20, every SOC state has a path of length at most 28.')
if __name__=='__main__':main()
