"""DINO26b3. Transfer from synthetic winners, including wrong or marginal sites.

A training site is either the edited support's centroid (b2) or a true
peak selected without the synthetic mask. Labels here are for the latter.
All training products are different from the deployment product.
"""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from mapfusion.subpixel import move,SUB
from scorecard import read,parents,table,metric,dump_metrics
from subpatch.features import N,PENALTY,quantize,ridge,features
from subpatch.fixed import BUDGET
from subpatch.learn import evaluate,aggregate

SHIFT=("values3","joined")


def labels(sites,index,raster):
    n=len(sites)
    centers=np.stack(np.divmod(sites,N),axis=2)+.5
    contained=np.zeros((n,2,2))
    relative=np.zeros_like(contained)
    fraction=np.zeros((n,2))
    for i,(a,b) in enumerate(zip(index[:-1],index[1:],strict=True)):
        assert a<b
        loc=(np.stack(np.divmod(raster[a:b],1024),axis=1)+.5)*(N/1024)
        delta=loc[None,:,:]-centers[i,:,None,:]
        relative[i]=delta.mean(1)
        for j in range(2):
            near=((delta[j]>=-.5)&(delta[j]<.5)).all(-1)
            fraction[i,j]=near.mean()
            if near.any():
                contained[i,j]=delta[j,near].mean(0)
    return relative.reshape(-1,2),contained.reshape(-1,2),fraction.flatten()


def rows(x,hand):
    return dict(values3=x["values3"],joined=np.hstack([x["values3"],x["normalized"],
        x["neighbors"],hand["median"],hand["warm"],hand["grad_center"],hand["abs_center"]]))


def read_set(job):
    cfg=read(job)
    assert cfg["inactive"]==0
    def get(key):
        with np.load(parent_file(job,key+".npz")) as f:
            ix,hand,x=features({k:f[k] for k in f.files},slice(0,2),cfg["mu"],cfg["sd"])
        return ix,hand,rows(x,hand)
    active,a,x=get("edited")
    real,h,test=get("real")
    with np.load(parent_file(job,"truth.npz")) as f:
        rel,inside,portion=labels(active,f["index"],f["raster"])
    contact=portion>0
    close=np.max(abs(rel),axis=1)<=1.5
    onscreen=np.max(abs(rel),axis=1)<=.5
    tag=rel.clip(-.5,.5)
    median=a["median"].clip(-.5,.5)
    all_=np.ones_like(close)
    out={"center":(onscreen,tag),"contact":(contact,inside),"near":(close,tag),
         "all_zero":(all_,inside),"all_median":(all_,np.where(contact[:,None],inside,median))}
    # A cyclic shift of complete pairs, within product, site, shape and
    # peak order. Include misses in both the original and null labels.
    null=np.roll(inside.reshape(16,20,3,2,2),7,axis=0).reshape(-1,2)
    out["all_shuffled"]=all_,null
    counts=[]
    for q in range(2):
        sub=np.arange(len(rel))%2==q
        counts.append(dict(product=cfg["product"],rank=q+1,n=sub.sum(),contact=contact[sub].sum(),
            inside=onscreen[sub].sum(),near=close[sub].sum(),coverage=portion[sub].mean(),
            median_error=np.linalg.norm(median-inside,axis=1)[sub&contact].mean()))
    return dict(x=x,y=out,test=test,real=real,h=h,ids=cfg["ids"],stats=counts)


def predict(sets,p,prior):
    d=sets[p]
    with np.load(parent_file(prior,p+".pred.npz")) as f:
        assert np.array_equal(d["real"],f["sites"])
        baseline={k:f[k+".value"].reshape(-1,2) for k in ("zero","warm","median","values3","values3.scramble")}
        for k in ("zero","warm","median"):
            np.testing.assert_allclose(d["h"][k],baseline[k],atol=1.e-12,rtol=0)
    models={}
    values=dict(baseline)
    for method in SHIFT:
        for key in sets[p]["y"]:
            xs=[];ys=[]
            for other in P:
                if other==p:
                    continue
                src=sets[other]
                sub,v=src["y"][key]
                xs.append(src["x"][method][sub])
                ys.append(v[sub])
            b,intercept=ridge(np.concatenate(xs),np.concatenate(ys))
            name=method+"."+key
            models[name+".weight"]=b
            models[name+".bias"]=intercept
            values[name]=d["test"][method]@b+intercept
    for k in ("values3","values3.scramble","values3.near","values3.contact","joined.near","joined.contact","warm"):
        values[k+".half"]=.5*(values[k].clip(-.5,.5)+values["median"].clip(-.5,.5))
    loc={k:move(d["real"],N,quantize(v.reshape(-1,2,2))) for k,v in values.items()}
    np.savez_compressed(OUT/(p+".models.npz"),**models)
    np.savez_compressed(OUT/(p+".pred.npz"),sites=d["real"],**{k+".value":v.reshape(-1,2,2) for k,v in values.items()},
                        **{k+".ix":v for k,v in loc.items()})
    return loc


def main():
    prior=parents()[0]
    info=read(prior)
    assert info["inactive"]==0
    sets={p:read_set(info["index"][p]) for p in P}
    table("selected.csv",[r for p in P for r in sets[p]["stats"]])
    preds={}
    for p in P:
        expired()
        preds[p]=predict(sets,p,prior)
        print("predicted",p,flush=True)
    by=[r for p in P for r in evaluate(info["fixed"],p,sets[p]["ids"],preds[p])]
    for p in P:
        with np.load(parent_file(prior,p+".areas.npz")) as f, np.load(OUT/(p+".areas.npz")) as a:
            for name in ("tiny","sizes","zero","warm","median","values3","values3.scramble"):
                np.testing.assert_array_equal(a[name],f[name])
    overall=aggregate(by)
    for r in overall:
        r["key"]=r["arm"]+".a"+str(r["area"])
    table("macro.csv",overall)
    table("by.csv",by)
    dump_metrics([metric("DINO26b3","six-dev",d["key"],"m14_cover",d["m14_cover"],"ratio","macro.csv") for d in overall])
    save("summary.json",dict(source=prior,fixed=info["fixed"],penalty=PENALTY,areas=BUDGET,sub=SUB,
        methods=SHIFT,training="Two observed peaks per edited image, leave one product out. Fit before masks.",
        evaluation="Only early positive locations change. Same 2x3x3 high report, gates and scores as b2.",
        average="Average clipped continuous median and learned offsets before quantization."))


if __name__=="__main__":
    main()
