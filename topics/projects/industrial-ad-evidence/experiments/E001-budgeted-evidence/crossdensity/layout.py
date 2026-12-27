"""NI01. Symmetric oracle layouts on a 24 by 24 LLaVA feature grid."""
from itertools import product
from math import fsum
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import OUT,save,sha
from identical.freeze import restore
from multitask.regions import areas
from multitask.release import BOX,load
from scorecard import parents,table

TASKS=("loc","class","describe","reason")
K=12
SEED="NI01/20261227"
BASE=("mean","hot.detail","hot.repeat","cold.detail","cold.repeat")
ARMS=("full",*BASE,*("tight_"+a for a in BASE))


def square(i,j):
    return (i//12-j//12)**2+(i%12-j%12)**2


def radius(i):
    return ((2*(i//12)-11)**2+(2*(i%12)-11)**2)//2


def cells(indices):
    return sorted(24*(2*(i//12)+y)+2*(i%12)+x for i in indices for y,x in product(range(2),repeat=2))


def coarse_choices(u,hot,uid):
    choices=[]
    for x,y in product(range(2),repeat=2):
        blocks=[]
        for i,j in product(range(y,11,2),range(x,11,2)):
            z=12*i+j
            grid=(z,z+1,z+12,z+13)
            if set(grid)&set(hot):
                continue
            blocks.append((fsum(u[k] for k in grid),sha(f"{SEED}/{uid}/{z}".encode()),grid))
        assert len(blocks)>=25-K
        chosen=sorted(blocks)[:K]
        choices.append((fsum(v for v,h,p in chosen),tuple(h for v,h,p in chosen),tuple(p for v,h,p in chosen)))
    return [list(g) for g in min(choices)[2]]


def plan(boxes,uid):
    areas2=[np.array(areas(b,n=12),float) for b in boxes]
    normalized=[v/v.sum() for v in areas2]
    u=(normalized[0]+normalized[1])*.5
    nonzero=np.flatnonzero(u).tolist()
    hot=sorted(range(144),key=lambda i:(-u[i],min(square(i,j) for j in nonzero),i))[:K]
    coarse=coarse_choices(u,hot,uid)
    merged={i for g in coarse for i in g}
    assert not merged&set(hot) and len(merged)==4*K
    candidates=[j for j in range(144) if j not in merged and j not in hot]
    # Prefer zero-overlap controls, then match radius, then central reflection.
    cost=np.array([[1e8*int(u[j]>0)+1e5*u[j]+1e4*abs(radius(i)-radius(j))+square(j,143-i)
                    for j in candidates] for i in hot])
    rr,cc=linear_sum_assignment(cost)
    assert rr.tolist()==list(range(K))
    cold=[candidates[j] for j in cc]
    def frac(ix):
        return [float(v[sorted(ix)].sum()) for v in normalized]
    return dict(hot=hot,cold=cold,coarse=coarse,hot_frac=frac(hot),cold_frac=frac(cold),
                merged_frac=frac(merged),occupied=len(nonzero),clean=not any(u[i] for i in merged|set(cold)),
                radius_gap=sum(abs(radius(i)-radius(j)) for i,j in zip(hot,cold))/2/K,
                separation=sum(square(i,j) for i,j in zip(hot,cold))/K)


def pieces(layout,region):
    fine=layout[region]
    coarse=layout["coarse"]
    merged={k for g in coarse for k in g}
    assert len(set(fine))==K and not merged&set(fine)
    # (native rows, parent mean cell for repeated and singleton cells)
    spans=[(cells(g),None) for g in coarse]
    spans+=[(cells([i]),i) for i in range(144) if i not in fine and i not in merged]
    spans+=[([row],i) for i in fine for row in cells([i])]
    spans.sort(key=lambda v:v[0][0])
    assert len(spans)==144 and sorted(i for rows,k in spans for i in rows)==list(range(576))
    assert [len(rows) for rows,k in spans].count(1)==48
    return spans


def jobs(frozen):
    return [(d,rs) for d,rs in restore(frozen) if d["task"] in TASKS]


def main():
    boxes=load("mmad_bbox.json",BOX)
    records=[]
    for d,rs in jobs(parents()[0]):
        assert all(r["status"]=="abnormal" for r in rs)
        b=[boxes[r["id"]] for r in rs]
        p=plan(b,d["uid"])
        rev=plan(b[::-1],d["uid"])
        assert all(p[k]==rev[k] for k in ("hot","cold","coarse"))
        for region in ("hot","cold"):
            pieces(p,region)
        records.append(dict(uid=d["uid"],task=d["task"],pilot=d["pilot"],layout=p))
    assert len(records)==92 and sum(t["pilot"] for t in records)==16
    with (OUT/"layout.jsonl").open("x") as f:
        for r in records:
            print(json.dumps(r,allow_nan=False),file=f)
    rows=[]
    for g in ("all","pilot","rest",*TASKS):
        arr=[r["layout"] for r in records if g in ("all",r["task"],"pilot" if r["pilot"] else "rest")]
        rows.append(dict(group=g,n=len(arr),clean=sum(v["clean"] for v in arr),
                         **{k:np.mean([v[k] for v in arr]) for k in
                            ("hot_frac","cold_frac","merged_frac","occupied","radius_gap","separation")}))
    table("placement.csv",rows)
    save("summary.json",dict(inputs=parents(),seed=SEED,k=K,n=len(records),arms=ARMS,box=BOX,
                             digest=sha((OUT/"layout.jsonl").read_bytes())))


if __name__=="__main__":
    main()
