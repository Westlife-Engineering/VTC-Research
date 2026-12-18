"""Exhaustive oracle for the post hoc interval optimization."""
import numpy as np
from policy_windows import solve, scores


def check(seed,n):
    rng=np.random.default_rng(seed)
    cuts=np.r_[0.,rng.uniform(.0001,.005,n).cumsum()]
    raw=np.packbits(rng.random((n,3,2000))<rng.uniform(.91,1.,(n,1,1)),axis=-1)
    for i in range(1,n,4):
        raw[i]=raw[i-1]
    levels=(1000,1400,1800,1999)
    targets=(.003,.01,.05,cuts[-1])
    got={(k,t):v.min()if k=='minimum_width'else cuts[j+1]-cuts[i]
         for k,t,i,j,v in solve(raw,cuts[:-1],cuts[1:],levels,targets)}
    want={}
    for i in range(n):
        for j in range(i,n):
            width=cuts[j+1]-cuts[i]
            v=scores(np.bitwise_and.reduce(raw[i:j+1],axis=0))
            for cut in levels:
                if v>cut:
                    k='widest',cut
                    want[k]=max(want.get(k,0),width)
            for t in targets:
                if v>1000 and width>=t:
                    k='minimum_width',t
                    want[k]=max(want.get(k,0),v)
    assert want==got,(want,got)


if __name__=='__main__':
    for i in range(20):
        check(42+i,i+1)
    print('passed 20 exhaustively enumerated cases')
