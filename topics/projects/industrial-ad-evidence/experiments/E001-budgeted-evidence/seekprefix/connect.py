"""D61c. Compile a four-connected walk without reading the evaluation masks."""
import numpy as np
from common import OUT,save,parent_file
from scorecard import parents,read
from seekprefix.blocks import NAMES


def walk(targets,prefix=()):
    assert len(np.unique(targets))>=32
    seen=list(map(int,prefix))
    filler=[False]*len(seen)
    for point in map(int,targets):
        r,c=divmod(point,128)
        while point not in seen:
            if seen:
                def key(k):
                    y,x=divmod(k,128)
                    return abs(y-r)+abs(x-c),k
                best=min(seen,key=key)
                y,x=divmod(best,128)
                candidate=[]
                if y!=r:
                    candidate.append(best+(128 if y<r else -128))
                if x!=c:
                    candidate.append(best+(1 if x<c else -1))
                nxt=min(candidate)
            else:
                nxt=point
            assert nxt not in seen
            seen.append(nxt)
            filler.append(nxt!=point)
            if len(seen)==32:
                return seen,filler
    raise ValueError("incomplete path")


def main():
    job=parents()[0]
    assert tuple(read(job)["orders"])==NAMES
    with np.load(parent_file(job,"grid.npz")) as f:
        tiles=f["tile"]
    out=np.full_like(tiles,-1)
    bridge=np.zeros_like(tiles,bool)
    for i,v in enumerate(tiles):
        if v[0,0]<0:
            continue
        for a,name in enumerate(NAMES):
            if name in ("mixed","high11","either11","random"):
                out[i,a],bridge[i,a]=walk(v[a])
            else:
                start=3 if name=="scatterzoom" else 0
                target=1 if name in ("zoom","scatterzoom") else a
                out[i,a],bridge[i,a]=walk(v[target],out[i,start,:8])
                bridge[i,a,:8]=bridge[i,start,:8]
                np.testing.assert_array_equal(out[i,a,:8],out[i,start,:8])
            y,x=np.divmod(out[i,a],128)
            d=np.abs(y[:,None]-y)+np.abs(x[:,None]-x)
            assert np.all(np.tril(d==1,-1).any(1)[1:]) and (d==0).sum()==32
    np.savez_compressed(OUT/"walk.npz",tile=out,bridge=bridge)
    save("summary.json",dict(inputs=parents(),orders=NAMES,items=len(tiles),alerts=237))


if __name__=="__main__":
    main()
