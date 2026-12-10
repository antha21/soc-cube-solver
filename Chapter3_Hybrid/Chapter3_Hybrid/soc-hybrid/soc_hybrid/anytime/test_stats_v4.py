"""Independent finite enumeration checks tied and zero-difference signed ranks."""
import itertools
from stats_v4 import signed_rank,contrast
def main():
    for diff in ([0,0],[-2,2,0,1],[1,1,1,-1],[-1,3,4,0,5],[-2,-2,-1,0,-1,2]):
        d=[x for x in diff if x]
        ranks=[1+sum(abs(y)<abs(x) for y in d)+(sum(abs(y)==abs(x) for y in d)-1)/2 for x in d]
        obs=abs(sum(r*(1 if x>0 else -1) for x,r in zip(d,ranks)))
        tails=sum(abs(sum(s*r for s,r in zip(signs,ranks)))>=obs for signs in itertools.product((-1,1),repeat=len(d)))
        assert tails/2**len(d)==signed_rank(d)
    a={'chapter1_000':{'length':4},'chapter1_001':{'length':None}}
    r=contrast(a,a,'control','length')
    assert r['n']==1 and r['ci95']==[0,0] and r['permutation_mc']==1 and r['wilcoxon_exact']==1
    print('PASS: exact signed-rank ties, zeros, finite enumeration, missing pairs and zero-effect bootstrap.')
if __name__=='__main__':main()
