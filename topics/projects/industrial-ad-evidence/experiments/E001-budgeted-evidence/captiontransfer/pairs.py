"""OX. Matrix rows are descriptions, columns are pictures. One product at a time."""
from itertools import combinations, product
import re

import numpy as np


def omit_name(s, category):
    return re.sub(r"\b"+re.escape(category)+r"s?\b","",s,flags=re.I).strip()


def designs(m):
    assert m in (2,4)
    a, b = range(m), range(m,2*m)
    own, other, within = [], [], []
    for i,j in product(a,b):
        own.append((i,j,i,j))
        other.extend((i,j,k,l) for k,l in product(a,b) if k!=i and l!=j)
    for group in (a,b):
        within.extend((i,j,i,j) for i,j in combinations(group,2))
    assert len(other)==len(own)*(m-1)**2
    return {k:np.asarray(v) for k,v in zip(("own","other","within"),(own,other,within))}


def margins(sim, tests):
    i,j,k,l = tests.T
    x = sim[i,k]-sim[i,l]
    y = sim[j,l]-sim[j,k]
    return np.column_stack([x+y,x,y])


def summary(data, base):
    assert data.shape==base.shape and np.isfinite(data).all()
    diff,x,y = data.T
    won, tied = diff>0,diff==0
    before = base[:,0]>0
    return dict(n=len(data),win=int(won.sum()),tie=int(tied.sum()),lose=int((diff<0).sum()),
                balanced=float(won.mean()+.5*tied.mean()),single=int((data[:,1:]>0).sum()),
                single_tie=int((data[:,1:]==0).sum()),both=int(((x>0)&(y>0)).sum()),
                avg_delta=float(diff.mean()),tiny=int(((abs(diff)<1e-5)&~tied).sum()),
                gain_vs_full=int((~before&won).sum()),loss_vs_full=int((before&~won).sum()))
