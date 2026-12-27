"""D46b. Hold reference processing fixed and condition on structure and border."""
from dataclasses import asdict, replace
import numpy as np
import torch
from common import OUT, parent_file, save
from contrast.score import P
from evidence.verify import groups
from fastpixels import prepare
from reexpand.dense import collect
from reexpand.propose import Tap
from reexpand.stage import Route
from scorecard import parents, read, table
from smalltower.encoder import Small
from structuretest.policies import Alternative, selections

ORDER={"aligned":"AA","context":"CC","AC":"AC","CA":"CA",
       "S1A":"1A","S2A":"2A","S3A":"3A","S4A":"4A","HA":"HA","AS1":"A1","S1S1":"11"}


def modes(k):
    return ORDER if k==98 else dict(ORDER,pair="PP",AP="AP",PA="PA")


def stratify(x,keep,p):
    n,d=x.shape
    assert d==784 and np.isfinite(x).all()
    # Tie ranks by original position. 16 strata of exactly 49 cells each.
    rank=np.argsort(np.argsort(-x,axis=1,kind="stable"),axis=1)
    i,j=divmod(np.arange(d),28)
    margin=np.minimum.reduce([i,j,27-i,27-j])
    edge=np.searchsorted([1,2,4,8],margin,side="right")
    group=rank//49*5+edge
    offsets=np.arange(n)[:,None]*80
    layer=(offsets+group).ravel()
    count=np.bincount(layer[keep.ravel()],minlength=n*80)
    starts=np.bincount(layer,minlength=n*80).cumsum()
    prev=starts-np.bincount(layer,minlength=n*80)
    def allocate(order):
        ix=np.lexsort((order.ravel(),layer))
        chosen=ix[np.arange(n*d)-prev[layer[ix]] < count[layer[ix]]]
        out=np.zeros(n*d,bool)
        out[chosen]=True
        np.testing.assert_array_equal(np.bincount(layer[out],minlength=n*80),count)
        return out.reshape(n,d)
    controls={"H":allocate(rank)}
    for seed in range(1,5):
        rng=np.random.default_rng([4601,seed,P.index(p)])
        controls[str(seed)]=allocate(rng.random((n,d)))
    return controls,count.reshape(n,80)


def masks(p,prior,depth,k):
    rows,h,_,refs=groups(p)
    items=refs+rows+h
    assert read(depth,p+".json")["ids"]==[r["id"] for r in items]
    cfg=read(depth)
    assert cfg["depth"]==3 and not cfg["probe"]
    features=np.load(parent_file(depth,p+".npy"))
    ctx=features[:,cfg["names"].index("context")]
    keep={}
    with np.load(parent_file(prior,p+".npz")) as z:
        for signal,key in (("aligned","A"),("context","C")):
            name=Route(784,12,3,12,k,signal=signal).name
            keep[key]=selections(np.vstack([z[name+".refs"],z[name+".kept"]]),k)
            x=features[:,cfg["names"].index(signal)]
            ix=np.argsort(-x,axis=1,kind="stable")[:,:k]
            assert np.take_along_axis(keep[key],ix,axis=1).all()
        if k==392:
            name=Route(784,12,3,12,k,signal="pair").name
            keep["P"]=selections(np.vstack([z[name+".refs"],z[name+".kept"]]),k)
    changes,counts=stratify(ctx,keep["A"],p)
    assert np.all(counts.sum(1)==k)
    keep.update(changes)
    out={name:np.vstack([keep[b][:8],keep[a][8:]]) for name,(a,b) in modes(k).items()}
    return out,counts


def verify(p,prior,k,schedules,stages):
    checked=0
    with np.load(parent_file(prior,p+".npz")) as a,np.load(OUT/(p+".npz")) as z:
        for r,stage in stages.items():
            s=r.signal
            expected=schedules[s]
            assert stage.index==len(expected)
            got=selections(np.vstack([z[r.name+".refs"],z[r.name+".kept"]]),k)
            np.testing.assert_array_equal(got,expected)
            if s in ("aligned","context","pair"):
                for key in ("field","score","ix","near","third","point"):
                    np.testing.assert_array_equal(a[r.name+"."+key],z[r.name+"."+key])
                checked+=z[r.name+".field"].size
    return checked


@torch.inference_mode()
def main():
    asset,fit,prior,depth=parents()[:4]
    k=read(prior)["k"]
    assert k in (98,392) and read(prior)["fit"]==fit
    prepare([784])
    tower=Small(asset)
    taps={3:Tap(tower,3)}
    # Use exactly the same captured schedule replay as the donor arm of a1.
    # The labels outside the graph describe which priority map is supplied.
    template=Route(784,12,3,12,k,signal="donor")
    stages={replace(template,signal=s):Alternative(tower,template) for s in modes(k)}
    stats=[]
    verified=0
    for p in P:
        schedules,counts=masks(p,prior,depth,k)
        np.save(OUT/(p+".strata.npy"),counts,allow_pickle=False)
        for r,stage in stages.items():
            stage.load({"donor":schedules[r.signal]})
        stats.extend(collect(p,stages,taps,fit,prior,False))
        verified+=verify(p,prior,k,schedules,stages)
    table("by.csv",stats)
    save("summary.json",dict(asset=asset,fit=fit,prior=prior,depth=depth,k=k,probe=False,
        routes={r.name:asdict(r) for r in stages},verified=verified,mode=modes(k),
        peak_mib=torch.cuda.max_memory_allocated()/2**20,
        check="AA CC and any PP exact, D37c A and C exact, all assignments checked",
        strata="16 context ranks x border in 0 1 2-3 4-7 8+, exact per item",
        order="query then reference. A aligned C context P pair H highest-context 1..4 same counts random",
        simulation="only decisions replayed. Every item re-encoded for every route, no speed assertion"))


if __name__=="__main__":
    main()
