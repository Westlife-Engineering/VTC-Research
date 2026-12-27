"""DINO28c. Attribute a radius effect to the witness, the location, or a placebo."""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from frontier.quality import aggregate
from reliability.adjust import analyze
from scorecard import parents,read,table,metric,dump_metrics

N_RANDOM=32
SEED=28027


def radii(dist,where,leave):
    m=dist.shape[1]
    n=round(m**.5)
    assert n*n==m
    base=dist.min(2)
    index=dist.argmin(2)
    witness=np.take_along_axis(where,index[:,:,None],axis=2)[:,:,0]
    prior=leave.min(2)
    u=float(np.median(prior))
    def apply(value):
        return base-.5*(value-u)
    yield "raw",base
    yield "own",apply(prior[index,witness])
    for i in range(1,8):
        yield f"rotate{i}",apply(prior[(index-i)%8,witness])
    mean=prior.mean(0)
    excl=(prior.sum(0)-prior)/7
    yield "other_mean",apply(excl[index,witness])
    yield "mean",apply(mean[witness])
    yield "query",apply(mean[None,:])
    yield "global",apply(prior.mean(1)[index])
    yield "within",apply(prior[index,witness]-mean[witness]+u)
    for label,x,y in (("north",0,-1),("south",0,1),("west",-1,0),("east",1,0),
                       ("half_x",n//2,0),("half_y",0,n//2),("both",n//2,n//2)):
        shifted=np.roll(prior.reshape(8,n,n),(x,y),(2,1)).reshape(8,m)
        yield label,apply(shifted[index,witness])
    # A bank-wise random permutation violates both the witness and
    # location correspondences but keeps each bank's radius distribution.
    for i in range(N_RANDOM):
        rng=np.random.default_rng([SEED,n,i])
        shuffled=np.stack([rng.permutation(row) for row in prior])
        yield f"perm{i:02d}",apply(shuffled[index,witness])


def main():
    prev=parents()[0]
    meta=read(prev)
    job,fixed,side=meta["job"],meta["fixed"],meta["side"]
    rule="g2" if side<=392 else "far32"
    ref={"raw":"raw","own":"one.own.post","rotate1":"one.exchange.post","half_y":"one.shift.post"}
    by=[]
    for p in P:
        expired()
        by+=analyze(p,job,side,fixed,radii,(rule,))
        with np.load(parent_file(prev,p+".npz")) as before,np.load(OUT/(p+".npz")) as after:
            for k,source in ref.items():
                for key in ("ix","center","score","area"):
                    a=after[".".join((rule,k,key))]
                    b=before[".".join((rule,source,key))]
                    np.testing.assert_array_equal(a,b)
    stats=aggregate(by,dict.fromkeys(r["arm"] for r in by))
    null=[]
    for kind in ("rotate","perm"):
        records=[r for r in stats if r["family"].startswith(kind)]
        for field in ("micro","fp","m14","roc05","win","joint2048","half2048","m14_cover2048"):
            vals=np.array([r[field] for r in records])
            null.append(dict(arm=kind+"."+field,family=kind,field=field,n=len(vals),minimum=vals.min(),
                             mean=vals.mean(),maximum=vals.max(),sd=vals.std(),q05=np.percentile(vals,5),q95=np.percentile(vals,95)))
    table("macro.csv",stats)
    table("by.csv",by)
    table("null.csv",null)
    dump_metrics([metric("DINO28c","six-dev",d["arm"],"m14",d["m14"],"ratio","macro.csv") for d in stats])
    save("summary.json",dict(parent=prev,side=side,rule=rule,matched=ref,seed=SEED,draws=N_RANDOM,
        note="Per bank maps, the same random permutation indices across products. Permutations are reference diagnostics, conditionally on the same six products."))


if __name__=="__main__":
    main()
