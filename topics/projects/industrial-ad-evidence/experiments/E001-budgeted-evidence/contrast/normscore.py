"""H06. Is the absence of a normally large activation a useful anomaly score?

An image without any dropped-out events still has a defined score. Local ties
are broken by a single label-blind, hashed coordinate order and reported.
"""
import numpy as np
from common import expired, parent_file, save, read_jsonl, sha
from contrast.score import P, DEPTHS, NAMES, load, outliers
from evidence.verify import groups, mask_cells
from support.area import score
from scorecard import dump_metrics,metric,parents,read,table
from vision.analyze import reduce


def pooled(z,g):
    # Averages restricted to the observed cells at the boundary.
    h=z.reshape(-1,g,g)
    window=np.lib.stride_tricks.sliding_window_view
    a=np.pad(h,((0,0),(1,1),(1,1)))
    b=np.pad(np.ones((g,g)),1)
    return (window(a,(3,3),axis=(1,2)).sum((-2,-1))/window(b,(3,3)).sum((-2,-1))).reshape(len(h),g*g)


def candidates(norm,base,map_,g):
    n=g*g
    h,_=outliers(norm)
    hb,_=outliers(base)
    ref=hb.mean(0).reshape(1,n,4)
    hit=h.reshape(-1,n,4)
    gap=ref-hit.astype(float)
    absence=ref*(~hit)
    miss=absence.mean(-1)
    d=gap.mean(-1)
    # Contrast background density against current density, and fixed-cell versus
    # neighborhood changes. This is marker absence, no image label required.
    yield "base",map_
    yield "count",-hit.astype(float).mean(-1)
    yield "missing",miss
    yield "excess",d
    yield "nearMissing",pooled(miss,g)
    yield "nearLoss",pooled(d,g)
    yield "nearGain",-pooled(d,g)
    # Exclude cells with any large activations, with position-only and circular
    # shifts as controls. A partial cell may still contain informative patches.
    order=np.argsort(-ref.max(-1),axis=1,kind="stable").argsort(axis=1)
    flag=hit.any(-1)
    prior=order<flag.sum(-1,keepdims=True)
    wrong=np.roll(flag.reshape(-1,g,g),g//2,axis=1).reshape(-1,n)
    assert (flag.sum(-1)==prior.sum(-1)).all()
    assert (flag.sum(-1)==wrong.sum(-1)).all()
    for label,mask in [("veto",flag),("prior",prior),("shift",wrong)]:
        yield label,np.where(mask,-1.,map_)
    # This sensitivity comparison uses the same retrieval heatmap, not a
    # claim of saving computation at inference.
    for label,x in [("weight",miss),("nearWeight",pooled(miss,g))]:
        yield label,map_*(1.+x)


def main():
    root,*runs=parents()
    src=read(root)["index"]
    controls={read(run)["size"]:run for run in runs[:2]}
    data=[];effects=[];sparsity=[]
    for size in ("3B","7B"):
        ctrl=controls[size]
        cfg=read(ctrl)
        assert cfg["root"]==root
        queries=read_jsonl(parent_file(ctrl,"predictions.jsonl"))
        assert len(queries)==96
        for side in (392,672):
            grid=side//28
            k=2 if side==392 else 6
            for p in P:
                expired()
                a,b,c,rows,h,g,maps,norms=load(src[p][str(side)][size])
                assert (a,b,c)==(p,side,size)
                refs=groups(p)[3]
                check=[r for r in queries if r["product"]==p and r["side"]==side]
                assert [r["id"] for r in check]==[r["id"] for r in refs]==cfg["refs"][p]
                v=np.load(parent_file(ctrl,f"{p}-{side}.npy"),allow_pickle=False)
                assert v.shape==(8,len(DEPTHS),grid*grid*4)
                assert all(sha(x.tobytes())==r["norm"] for x,r in zip(v,check,strict=True))
                pos,neg=g["pos"],g["neg"]
                dev=np.r_[pos,neg]
                counts=mask_cells([rows[i] for i in pos],grid)
                # One grid permutation for all arms and all objects in this
                # product, followed by stable sorting. No outcomes in the seed.
                seed=int(sha(f"H06/{p}/{side}".encode())[:8],16)
                order=np.random.default_rng(seed).permutation(grid**2)
                for depth in (18,20,23):
                    j=DEPTHS.index(depth)
                    m=maps[:,NAMES.index(f"b{depth}")]
                    flag=outliers(norms[:,j])[0].reshape(len(m),-1,4)
                    any_high=flag.any(-1)
                    full=flag.all(-1)
                    cells=np.argsort(-m[dev],axis=1,kind="stable")[:,:k]
                    counts4=counts>0
                    affected=(any_high[pos]&counts4).any(-1)
                    total=dict(size=size,side=side,depth=depth,product=p,n_dev=len(dev),
                               high_patch=flag[dev].mean(),any_high=any_high[dev].mean(),
                               all_high=full[dev].mean(),cells_affected=int(affected.sum()),
                               all_lost=int(((any_high[pos]|~counts4).all(-1)).sum()),
                               veto_top=int(np.take_along_axis(any_high[dev],cells,1).any(-1).sum()))
                    sparsity.append(total)
                    for method,x in candidates(norms[:,j],v[:,j],m,grid):
                        tag=f"{size}.{side}.b{depth}.{method}"
                        d,obs=score(p,side,rows,g,counts[:,order],x[:,order],tag,k)
                        peaks=np.partition(x[dev],-k,axis=-1)[:,-k]
                        ties=((x[dev]>=peaks[:,None]).sum(-1)>k)
                        d.update(size=size,depth=depth,method=method,loc_ties=int(ties.sum()))
                        if method=="base":
                            old=obs
                            z=reduce(x,k)
                        delta=abs(reduce(x,k)-z)
                        d["mae"]=delta[dev].mean()
                        for key in ("micro","fp","hit","both"):
                            d[key+"_up"]=int((obs[key]&~old[key]).sum())
                            d[key+"_down"]=int((~obs[key]&old[key]).sum())
                        data.append(d)
    macro=[];tally=[];metrics=[]
    for tag in dict.fromkeys(r["arm"] for r in data):
        part=[r for r in data if r["arm"]==tag]
        assert len(part)==6
        row={k:part[0][k] for k in ("arm","size","side","depth","method","k")}
        cnt="tp fp micro win tie tiny_hit tiny_hit_alert null loc_ties micro_up micro_down fp_up fp_down hit_up hit_down both_up both_down"
        row.update({k:sum(r[k] for r in part) for k in cnt.split()})
        row.update({k:np.mean([r[k] for r in part]) for k in ("auc_all","tiny_roc05","tiny_pixel","mae")})
        macro.append(row)
        if row["depth"]==20:
            print(tag,*(round(row[k],3) for k in "auc_all tiny_roc05 micro fp win tiny_hit loc_ties".split()))
            metrics.append(metric("H06","six-dev",tag,"roc05_tiny",row["tiny_roc05"],"fraction","macro.csv"))
    for key in dict.fromkeys((r["size"],r["side"],r["depth"]) for r in sparsity):
        q=[r for r in sparsity if (r["size"],r["side"],r["depth"])==key]
        assert len(q)==6
        tally.append(dict(size=key[0],side=key[1],depth=key[2],
                          **{k:sum(r[k] for r in q) for k in ("cells_affected","all_lost","veto_top")},
                          **{k:np.mean([r[k] for r in q]) for k in ("any_high","all_high","high_patch")}))
    table("macro.csv",macro)
    table("product.csv",data)
    table("sparse.csv",tally)
    table("sparse-products.csv",sparsity)
    dump_metrics(metrics)
    save("summary.json",dict(root=root,refs=controls,n=506,positive=275,k=[2,6],depths=[18,20,23],
                             timing="No arithmetic or wall clock saved in this simulation.",
                             ties="fixed product-and-resolution seeded coordinate order for all arms and samples",
                             counterfactual="suppress any cell containing a high-norm patch, after heatmap production"))


if __name__=="__main__":
    main()
