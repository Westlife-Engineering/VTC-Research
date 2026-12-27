"""C16c. Exact integer ordering for two centers on different lattices."""
import json
import numpy as np
from common import OUT,expired,parent_file,read_jsonl,save,sha
from scorecard import parents,read
from semanticpair.review import VIEWS,SIZE,pixel_set

A=2048
GRID=4200
SPLITS=("nearest","q0","q1","q2","q3","q4","back1","back2","back3")


def center(j,n):
    assert GRID%n==0 and n in (300,840)
    y,x=divmod(int(j),n)
    return np.array([2*y+1,2*x+1],np.int64)*(GRID//n)*SIZE


def order(j,n):
    return pixel_set((j,j),n,A)


def d2(ids,x):
    y,z=np.divmod(ids,SIZE)
    # No packed raster key. 2*(2048*4200)^2 fits signed int64.
    return ((2*y+1)*GRID-x[0])**2+((2*z+1)*GRID-x[1])**2


def combine(a,b):
    v,ix=a
    w,jx=b
    ids=np.union1d(ix,jx)
    da,db=d2(ids,v),d2(ids,w)
    rows=ids[np.argsort(np.minimum(da,db),kind="stable")[:A]]
    shared=int(np.intersect1d(ix[:A//2],jx[:A//2],assume_unique=True).size)
    first=int((d2(rows,v)<=d2(rows,w)).sum())
    seq={"nearest":rows}
    for k in range(5):
        m=k*A//4
        left=ix[:m]
        right=jx[~np.isin(jx,left,assume_unique=True)]
        seq["q"+str(k)]=np.r_[left,right[:A-m]]
        if 0<k<4:
            right=jx[:A-m]
            left=ix[~np.isin(ix,right,assume_unique=True)]
            seq["back"+str(k)]=np.r_[right,left[:m]]
    assert set(seq)==set(SPLITS) and all(len(np.unique(v))==len(v)==A for v in seq.values())
    return seq,dict(shared=shared,first=first,distance=float(np.linalg.norm(v-w)/(2*GRID)))


def make(r):
    pts={}
    for name,tag in zip(("L","H"),VIEWS[:2],strict=True):
        report=r["output"][tag]
        n=report["n"]
        j,k=report["centers"]["VH"]
        pts[name]=[(center(i,n),order(i,n)) for i in (j,k)]
    def cost(a,b):
        return int(((a[0]-b[0])**2).sum())
    straight=sum(cost(a,b) for a,b in zip(pts["L"],pts["H"],strict=True))
    swapped=sum(cost(a,b) for a,b in zip(pts["L"],pts["H"][::-1],strict=True))
    rev=int(swapped<straight)
    states=dict(LL=pts["L"],HH=pts["H"],
                HL=(pts["H"][0],pts["L"][1]),LH=(pts["L"][0],pts["H"][1]),
                ML=(pts["H"][rev],pts["L"][1]),LM=(pts["L"][0],pts["H"][1-rev]))
    out={}
    for name,(a,b) in states.items():
        pix,geo=combine(a,b)
        if name in ("LL","HH"):
            report=r["output"][VIEWS[0 if name=="LL" else 1]]
            assert np.array_equal(pix["nearest"],pixel_set(report["centers"]["VH"],report["n"],A))
        out[name]=({k:sha(v.tobytes()) for k,v in pix.items()},geo,pix)
    return rev,out


def main():
    source=parents()[0]
    assert read(source)["counts"][4]==237
    n=0
    with (OUT/"supports.jsonl").open("x") as log:
        for r in read_jsonl(parent_file(source,"predictions.jsonl")):
            if not r["alert"]:
                continue
            expired()
            rev,out=make(r)
            compact={k:dict(sha=h,**geo) for k,(h,geo,_) in out.items()}
            print(json.dumps(dict(id=r["id"],swapped=rev,states=compact),allow_nan=False),file=log)
            n+=1
    assert n==237
    save("summary.json",dict(source=source,n=n,states=list(compact),splits=SPLITS,area=A,checks=n*len(compact)*len(SPLITS)))

if __name__=="__main__":
    main()
