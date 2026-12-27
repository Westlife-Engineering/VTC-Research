"""DINO29e4. Assemble paired score matrices, preserving role isolation."""
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from common import OUT,expired,save,sha,parent_file
from contrast.score import P
from reservoir.distances import extension
from scorecard import read,parents,table
from peakspace.peaks import select

STAGES=(8,16,32,48)
VIEWS=(280,588,784)
SEED=290442


@lru_cache(None)
def excluded(n):
    y,x=np.divmod(np.arange(n*n),n)
    offsets=[(i,j) for i in range(-2,3) for j in range(-2,3)
             if (i*i+j*j)*(1024**2)<=(32*n)**2]
    assert 32*n<3*1024
    return np.stack([(y+i).clip(0,n-1)*n+(x+j).clip(0,n-1) for i,j in offsets],1)


def fastscore(x,side):
    n=side//14
    if side==280:
        g=x.reshape(len(x),n//2,2,n//2,2).max(axis=(2,4)).reshape(len(x),-1)
        return np.partition(g,-2,axis=1)[:,-2:].astype(float).mean(1)
    ix=np.arange(len(x))
    top=x.argmax(1)
    dropped=excluded(n)[top]
    val=x[ix[:,None],dropped]
    x[ix[:,None],dropped]=-np.inf
    y=x.max(1)
    x[ix[:,None],dropped]=val
    return .5*(y.astype(float)+x[ix,top].astype(float))


def grow(cube,side,order,check=False):
    # Hold-out queries come first, followed by fixed T and dev. Trim each new
    # support item from the previous hold-out list before evaluating its column.
    idx=np.r_[order,np.arange(64,len(cube))]
    d=np.full((len(cube),cube.shape[-1]),np.inf,dtype=cube.dtype)
    last=0
    for m in STAGES:
        q=idx[m:]
        work=d[m:]
        assert not np.isin(order[:m],q).any() and np.array_equal(q[:64-m],order[m:])
        for j in order[last:m]:
            np.minimum(work,cube[q,j],out=work)
        score=fastscore(work,side)
        if check:
            slow=np.stack([cube[i,order[:m]].min(0) for i in q])
            np.testing.assert_array_equal(slow,work)
            np.testing.assert_array_equal(score,select(slow,side//14,"g2" if side==280 else "far32").score)
        yield m,score
        last=m


def panel(p):
    start,count=map(int,sys.argv[1:3])
    assert (start,count) in ((0,64),(64,192))
    prior,pool,*jobs=parents()[:5]
    ri=read(prior)
    with np.load(parent_file(prior,p+".npz"),allow_pickle=False) as a:
        ids=a["ids"].tolist()
        raw=a["raw"][:,[0,2,3]]
    normal=[r["id"] for r in extension(pool,p)]
    assert ids[16:72]==normal
    size=64+len(ids)-56
    seed=np.random.SeedSequence(SEED).spawn(len(P))[P.index(p)]
    rng=np.random.default_rng(seed)
    order=rng.random((256,64)).argsort(axis=1,kind="stable")[start:start+count]
    order=np.vstack([np.arange(64),order])
    assert all(np.array_equal(np.sort(x),np.arange(64)) for x in order)
    result={m:np.empty((count+1,size-m,len(VIEWS))) for m in STAGES}
    for k,(side,job) in enumerate(zip(VIEWS,jobs,strict=True)):
        expired()
        assert ri["cubes"][str(side)]==job
        meta=read(job,p+".json")
        assert meta["ids"][:size-64]==ids[:16]+ids[72:] and meta["refs"][8:]==normal
        assert len(set(meta["refs"]+meta["ids"][:size-64]))==size
        cube=np.load(parent_file(job,p+".npy"),mmap_mode="r",allow_pickle=False)[:size]
        for i,row in enumerate(order):
            if i%8==0:
                expired()
            for m,x in grow(cube,side,row,check=i<=1):
                result[m][i,:,k]=x
    np.testing.assert_array_equal(result[8][0],np.concatenate([raw[16:72],raw[:16],raw[72:]]))
    np.savez_compressed(OUT/(p+".npz"),order=order,**{str(k):v for k,v in result.items()})
    return dict(product=p,n_dev=size-80,start=start,count=count,
                original_scores=(size-8)*len(VIEWS),checks=2*len(STAGES)*len(VIEWS),
                first=sha(order[1].tobytes()),last=sha(order[-1].tobytes()))


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(panel,P))
    table("checks.csv",rows)
    save("summary.json",dict(prior=parents()[0],pool=parents()[1],views=VIEWS,seed=SEED,
          start=rows[0]["start"],count=rows[0]["count"],panels=rows,
          layout="Original order first, then permutations. Each stage gives held-out bank candidates, T16, dev.",
          checks="At m=8 original all rows exact. For first two orders all stages and sites matched direct evaluation."))


if __name__=="__main__":
    main()
