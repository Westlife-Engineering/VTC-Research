"""ND01. A shared layout for two real images: four cells gain three rows each."""
from itertools import product
from math import fsum

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import sha
from multitask.regions import areas,cells,square

K = 4
SEED = "ND01/20261227"


def coarse_choices(weights,hot,uid):
    # Each phase partitions a 6x6 subset into nine 2x2 blocks. Excluding four
    # selected cells leaves at least five eligible blocks in every phase.
    choices = []
    for x,y in product(range(2),repeat=2):
        blocks = []
        for i,j in product(range(3),repeat=2):
            z = (2*i+y)*7+2*j+x
            grid = (z,z+1,z+7,z+8)
            if set(grid)&set(hot):
                continue
            blocks.append((fsum(weights[k] for k in grid),sha(f"{SEED}/{uid}/{z}".encode()),grid))
        assert len(blocks)>=9-K
        chosen = sorted(blocks)[:K]
        choices.append((fsum(v for v,h,p in chosen),tuple(h for v,h,p in chosen),tuple(p for v,h,p in chosen)))
    return [list(z) for z in min(choices)[2]]


def plan(boxes,uid):
    hist = [np.array(areas(b),float) for b in boxes]
    normalized = [v/v.sum() for v in hist]
    # Equal mass for both products. Switching image order cannot change a location.
    u = (normalized[0]+normalized[1])*.5
    nonzero = np.flatnonzero(u).tolist()
    hot = sorted(range(49),key=lambda i:(-u[i],min(square(i,j) for j in nonzero),i))[:K]
    coarse = coarse_choices(u,hot,uid)
    merged = {i for z in coarse for i in z}
    assert not merged&set(hot) and len(merged)==4*K
    options = [i for i in range(49) if i not in merged and i not in hot]
    cost = np.array([[1e6*int(u[k]>0)+1e4*u[k]+1000*abs(square(k,24)-square(i,24))+square(k,48-i)
                      for k in options] for i in hot])
    rr,cc = linear_sum_assignment(cost)
    assert rr.tolist()==list(range(K))
    cold = [options[k] for k in cc]
    def covered(s):
        return [float(a[list(sorted(s))].sum()) for a in normalized]
    return dict(hot=hot,cold=cold,coarse=coarse,hot_frac=covered(hot),cold_frac=covered(cold),
                merged_frac=covered(merged),occupied=len(nonzero),clean=not any(u[i] for i in merged|set(cold)),
                distance=sum(abs(square(k,24)-square(i,24)) for i,k in zip(hot,cold)))


def pieces(z,region):
    assert region in ("hot","cold")
    blocks = z["coarse"]
    small = sorted(z[region])
    merged = [i for g in blocks for i in g]
    assert not set(merged)&set(small)
    kept = [i for i in range(49) if i not in merged and i not in small]
    spans = [(cells(g),cells(g)) for g in blocks]
    spans += [(cells([k]),cells([k])) for k in kept]
    spans += [([i],cells([k])) for k in small for i in cells([k])]
    spans.sort(key=lambda t:t[0][0])
    assert sorted(i for s,_ in spans for i in s)==list(range(196))
    assert len(spans)==49 and [len(s) for s,b in spans].count(1)==16
    return spans
