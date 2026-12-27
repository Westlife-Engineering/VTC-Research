"""Exact equal-cardinality supports on a square grid. No masks or image labels."""
from functools import lru_cache
import numpy as np


@lru_cache(None)
def shapes(k):
    """Fixed polyominoes. Translation-equivalent shapes share a representation."""
    assert 1<=k<=6
    if k==1:
        return (((0,0),),)
    found=set()
    for s in shapes(k-1):
        for r,c in s:
            for y,x in ((r-1,c),(r,c-1),(r+1,c),(r,c+1)):
                if (y,x) in s:
                    continue
                extended=s+((y,x),)
                a=min(u for u,v in extended)
                b=min(v for u,v in extended)
                found.add(tuple(sorted((u-a,v-b) for u,v in extended)))
    assert len(found)==(1,2,6,19,63,216)[k-1]
    return tuple(sorted(found))


@lru_cache(None)
def placements(grid,k,rect=False):
    """All in-frame translations. For k=6 a rectangle is 2x3 or 3x2."""
    pieces=[]
    for s in shapes(k):
        y,x=np.asarray(s,dtype=np.int32).T
        h,w=1+int(y.max()),1+int(x.max())
        if max(h,w)>grid or (rect and k==6 and {h,w}!={2,3}):
            continue
        j,i=np.indices((grid-h+1,grid-w+1),dtype=np.int32)
        pieces.append((j*grid+i).reshape(-1,1)+(y*grid+x)[None,:])
    all_ix=np.concatenate(pieces)
    assert np.all(all_ix[:,1:]>all_ix[:,:-1]) and all_ix.max()<grid*grid
    all_ix.setflags(write=False)
    return all_ix


def sums(x,loc):
    # Add planes in raster order. A batch never expands to B x candidates x k.
    out=x[:,loc[:,0]]
    for i in range(1,loc.shape[1]):
        out+=x[:,loc[:,i]]
    return out


def one(x,loc):
    result=[]
    for start in range(0,len(x),32):
        values=sums(x[start:start+32],loc)
        result.append(loc[values.argmax(1)])
    return np.concatenate(result)


def two(x,grid):
    """Maximize sum over two disjoint 4-connected triples. Touching is allowed.

    At most 3*6*3=54 translated triples intersect a fixed triple, including
    itself. With its partner fixed, one of the first 55 by score must be
    feasible. Replace each member in turn. An optimal pair therefore exists
    in this shortlist, also for tied scores. Small grids keep every placement.
    """
    loc=placements(grid,3)
    n=min(len(loc),55)
    assert grid>=3
    result=[]
    for start in range(0,len(x),64):
        val=sums(x[start:start+64],loc)
        ids=np.argsort(-val,kind="stable",axis=1)[:,:n]
        candidates=loc[ids]
        overlap=np.zeros((len(ids),n,n),bool)
        for i in range(3):
            for j in range(3):
                overlap|=candidates[:,:,None,i]==candidates[:,None,:,j]
        z=np.take_along_axis(val,ids,axis=1)
        opt=z[:,:,None]+z[:,None,:]
        opt[overlap]=-np.inf
        assert np.isfinite(opt.max((1,2))).all()
        which=opt.reshape(len(ids),-1).argmax(1)
        i=np.arange(len(ids))
        result.append(np.sort(np.concatenate([candidates[i,which//n],candidates[i,which%n]],1),1))
    return np.concatenate(result)


def supports(x,grid,k):
    x=x.astype(np.float64,copy=False)
    assert x.ndim==2 and x.shape[1]==grid**2 and k in (2,6) and np.isfinite(x).all()
    free=np.sort(np.argsort(-x,axis=1,kind="stable")[:,:k],axis=1)
    conn=one(x,placements(grid,k))
    out=dict(free=free,connected=conn)
    if k==6:
        out.update(rectangle=one(x,placements(grid,k,True)),pair=two(x,grid))
    def val(ix):
        return np.take_along_axis(x,ix,1).sum(1)
    for ix in out.values():
        assert ix.shape==(len(x),k) and (ix[:,1:]>ix[:,:-1]).all()
        assert (val(ix)<=val(free)+1e-13).all()
    if k==6:
        for key in ("connected","pair"):
            assert (val(out["rectangle"])<=val(out[key])+1e-13).all()
    return out


def components(ix,grid):
    """One root per connected component, and L1 diameter for each item."""
    row,col=ix//grid,ix%grid
    d=np.abs(row[:,:,None]-row[:,None,:])+np.abs(col[:,:,None]-col[:,None,:])
    reach=d<=1
    for j in range(ix.shape[1]):
        reach|=reach[:,:,j,None]&reach[:,None,j,:]
    root=reach.argmax(2)
    return root,d.max((1,2))
