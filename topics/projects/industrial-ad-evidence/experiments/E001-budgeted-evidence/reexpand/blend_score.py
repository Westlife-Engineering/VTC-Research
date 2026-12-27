"""DINO62b. One lookup per blended feature versus independent lookup of both fields."""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from mapfusion.subpixel import SUB
from reexpand.allocation import labels
from reexpand.blend import ALL,BLENDS,AFTER,UNIT,REFERENCE
from reexpand.dense import head,centers
from reexpand.robust import quality_at,fixed_metrics,reduce,block,chances
from reexpand.sensitivity import joint_delta
from reexpand.split_score import pooled
from reservoir.guard import targets
from reviewpath.cpu import Review
from scorecard import parents,read,table,metric,dump_metrics


def comparisons():
    for arm in ALL:
        if arm!="b11":
            yield "reference",arm,"b11"
    for spec in BLENDS:
        yield "feature_map",UNIT[spec],AFTER[spec]
        ref="b"+str(spec[-1])
        if ref!="b11":
            for k in (UNIT[spec],AFTER[spec]):
                yield "deepest",k,ref


def collect(job,old,info,p,engine):
    source=info["source"]
    assert read(old)["job"]==source
    rows,h,g,meta=block(source,p)
    assert read(job,p+".json")==dict(meta,observed=meta["ids"]+meta["rest"])
    model=head(info["fit"],p)
    dev=slice(16,len(rows))
    pos,tiny=labels(rows[dev])
    truth=targets(rows[dev])
    cache={};raw={};saved={};scores={}
    fold=info["fold"]
    with np.load(parent_file(job,p+".npz")) as f,np.load(parent_file(old,p+".npz")) as back:
        for arm,layers in ALL.items():
            expired()
            s,ix,pt,t,near=[f[arm+"."+k] for k in ("s","ix","point","third","near")]
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            np.testing.assert_array_equal(pt,centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,model))
            q,circle=quality_at(truth,pt[dev],56*SUB,tiny,engine,cache)
            if arm in ("b11","b12"):
                for k,v in (("s",s),("q",q),("circle",circle)):
                    np.testing.assert_array_equal(v,back[REFERENCE[layers[0]]+"."+k])
            m=fixed_metrics(rows,h,g,q,s)
            m.update(R30_circle_half=circle[:,1,1]@chances(s[dev],s[-56:],30,2))
            raw[arm]=(s,ix[dev],pt[dev],q[:,1])
            depth=max(layers)
            scores[arm]=dict(arm=arm,product=p,fold=fold,positions=3*3136+(depth-3)*1960,
                pairs=3*3137**2+(depth-3)*1961**2,**m)
            saved[arm+".s"]=s
            saved[arm+".q"]=q
    pairs=[]
    for kind,a,b in comparisons():
        x,i,c,u=raw[a]
        y,j,d,v=raw[b]
        delta=joint_delta(pos,tiny,(x[dev],x[-56:],u),(y[dev],y[-56:],v))
        for k in ("m14","m14_half","T_micro","T_half2048","T_fp","R30c_half2048","R30_all_half2048",
                  "R30_circle_half","R30_half512","pure","win","roc05_half"):
            delta[k]=scores[a][k]-scores[b][k]
        delta.update(changed_peaks=(i!=j).any(1).sum(),changed_centers=(c!=d).any(1).sum(),
                    changed_score=(x[dev]!=y[dev]).sum(),max_score=np.max(np.abs(x[dev]-y[dev])))
        for k,v in (("micro","R30_micro"),("fp","R30_fp"),("half","R30_half2048")):
            assert np.isclose(delta[k],scores[a][v]-scores[b][v])
        pairs.append(dict(contrast=kind,arm=a,ref=b,product=p,fold=fold,**delta))
    save(p+".json",meta)
    np.savez_compressed(OUT/(p+".npz"),**saved)
    print(p,fold,len(raw),flush=True)
    return list(scores.values()),pairs


def main():
    job,old=parents()[:2]
    info=read(job)
    assert not info["probe"] and info["arms"]=={k:list(v) for k,v in ALL.items()}
    engine=Review()
    by=[];paired=[]
    for p in P:
        a,b=collect(job,old,info,p,engine)
        by.extend(a)
        paired.extend(b)
    macro=reduce(by)
    table("by.csv",by)
    table("macro.csv",macro)
    table("paired.csv",pooled(paired))
    table("products.csv",paired)
    save("summary.json",dict(fold=info["fold"],job=job,old=old,arms=len(macro),engine=engine.meta,
        labels="B11 and B12 controls. R30 paired draws. Position counts assume one service path, not the extraction sweep."))
    dump_metrics([metric("DINO62b","six-dev",v["arm"],"R30_half",v["R30_half2048"],"items","macro.csv") for v in macro])


if __name__=="__main__":
    main()
