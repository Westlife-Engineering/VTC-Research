"""DINO54a. Package the identity-free VH head and compare it to the development LOPO head."""
import numpy as np
import sys
from common import OUT,expired,parent_file,save,sha
from blind.guard import PRODUCTS,parent,require
from mapfusion.subpixel import SUB,move
from reexpand.robust import block,quality_at,fixed_metrics,reduce
from reexpand.stage import Route
from reservoir.guard import targets
from reviewpath.cpu import Review
from scorecard import read,parents,table,metric,dump_metrics
from sealstage.rules import FIT,ASSET,ARMS,binary
from subpatch.features import quantize
from subpatch.service import local_features


def package():
    chain=parent(FIT,"DINO26b4-fit")
    w=[];b=[];digests=[]
    for p in sorted(PRODUCTS):
        with np.load(binary(chain,p+".models.npz")) as f:
            a=f["VH.weight"];v=f["VH.bias"].reshape(2)
        require(a.shape==(406,2) and np.isfinite(a).all() and np.isfinite(v).all(),"finite head")
        w.append(a);b.append(v)
        digests.append(sha(a.tobytes()+v.tobytes()))
    w=np.stack(w);b=np.stack(b)
    np.savez(OUT/"head.npz",w=w,b=b)
    return w,b,digests


def main():
    fit,asset,source=parents()[:3]
    fold=int(sys.argv[1]) if len(sys.argv)>1 else 0
    parent(source,f"DINO43a-{fold}")
    require(fold in range(8) and fit==FIT and asset==ASSET and read(source)["fit"]==FIT and read(source)["fold"]==fold,"wrong controls")
    parent(asset,"DINO1-assets")
    w,b,digests=package()
    engine=Review()
    by=[];checks=[]
    for p in PRODUCTS:
        rows,h,g,meta=block(source,p)
        sel=slice(16,len(rows))
        truth=targets(rows[sel])
        tiny=np.array([v["tiny"] for v in rows[sel]],bool)
        cache={};check={}
        with np.load(parent_file(source,p+".npz")) as f:
            for key,r in zip(ARMS,(Route(784,11),Route(784,11,3,11,392,"mean")),strict=True):
                expired()
                s,ix,near,t,loc=[f[r.name+"."+a] for a in ("s","ix","near","third","point")]
                x=local_features("VH",((near.astype(float)-s[:16].mean())/s[:16].std()).reshape(-1,9),
                                 None,t.astype(float).reshape(-1,384))
                full=np.stack([x@a+v for a,v in zip(w,b,strict=True)])
                own=sorted(PRODUCTS).index(p)
                clean=full[own]
                ensemble=full.mean(0)
                merged=x@w.mean(0)+b.mean(0)
                check[key+".id"]=meta["ids"]+meta["rest"]
                delta={}
                for hname,v in (("leave",clean),("six",ensemble),("fused",merged),("median",x[:,402:404]),
                                ("zero",np.zeros_like(clean))):
                    pt=move(ix,56,quantize(v.reshape(-1,2,2)))
                    if hname=="leave":
                        np.testing.assert_array_equal(pt,loc)
                    inv,circ=quality_at(truth,pt[sel],56*SUB,tiny,engine,cache)
                    check[key+"."+hname]=pt
                    delta[hname]=pt
                    by.append(dict(arm=key+"."+hname,product=p,fold=fold,positions=r.depth_cost,pairs=r.attention_cost,
                        changes=(pt[sel]!=loc[sel]).any(1).sum(),T_circle_half=(s[sel]>max(s[:16]))@circ[:,1,1],
                        **fixed_metrics(rows,h,g,inv,s)))
                checks.append(dict(product=p,arm=key,n=len(ix),fused_different=(delta["six"]!=delta["fused"]).any(1).sum(),
                                   max_difference=np.max(np.abs(ensemble-merged))))
        np.savez_compressed(OUT/(p+".npz"),**check)
        print(p,len(cache),flush=True)
    macro=reduce(by)
    table("by.csv",by)
    table("macro.csv",macro)
    table("checks.csv",checks)
    save("summary.json",dict(source=source,fold=fold,asset=ASSET,fit=FIT,hashes=digests,pack=sha((OUT/"head.npz").read_bytes()),
        head="six separate products in sorted order; predict continuous offsets, mean, then quantize once.",
        limits="Includes synthetic data from the evaluated product in five heads. Implementation test only.",engine=engine.meta))
    dump_metrics([metric("DINO54a","six-dev",v["arm"],"R30_half2048",v["R30_half2048"],"items","macro.csv") for v in macro])


if __name__=="__main__":
    main()
