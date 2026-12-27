"""DINO47a conditional alarm differences from an exact shared draw within each fold."""
import csv
from collections import defaultdict
import numpy as np
import pandas as pd
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from reexpand.allocation import labels
from reexpand.sensitivity import joint_delta
from reexpand.robust import chances
from scorecard import parents,read,table,metric,dump_metrics
from mergeheads.cross import pairs,name,panel

FIELDS="m14 m14_half m14_cover roc05_half win R30_half512 R30_circle_half R30c_half2048 R30c_fp T_half2048 T_fp R30_all_half2048 R30_ends_half2048".split()


def comparisons():
    for tag,early,late in pairs():
        key=lambda a,b:name(tag,a,b,early,late)
        m,q,v,r,s,t=key("11","11"),key("12","12"),key("12","11"),key("11","12"),key("avg","11"),key("avg","12")
        for candidate,base,title in ((s,m,"avg11-11"),(s,q,"avg11-12"),(s,v,"avg11-1211"),(s,t,"avg11-avg12"),
                (v,q,"1211-12"),(v,m,"1211-11"),(r,m,"1112-11"),(t,q,"avg12-12"),(t,m,"avg12-11")):
            yield tag,title,candidate,base


def main(cases=None):
    report=parents()[0]
    sources=read(report)["inputs"][:8]
    assert parents()[1:9]==sources
    with parent_file(report,"by.csv").open() as f:
        lookup={(int(r["fold"]),r["product"],r["arm"]):r for r in csv.DictReader(f)}
    rng=np.random.default_rng(4701)
    cases=list(comparisons()) if cases is None else cases
    by=[]
    ident=[]
    item=[]
    draws=[]
    for p in P:
        rows,h,g,refs=groups(p)
        dev=rows[16:]
        pos,tiny=labels(dev)
        block=np.zeros((4096,len(dev)),np.int32)
        for valid in (tiny,pos&~tiny,~pos):
            k=int(valid.sum())
            if k: block[:,valid]=rng.multinomial(k,np.full(k,1/k),size=len(block))
        draws.append(block)
        ident.extend(dict(product=p,id=r["id"],tiny=bool(r["tiny"]),label=int(r["label"])) for r in dev)
        sums=np.zeros((len(dev),len(cases),4),float)
        for fold,job in enumerate(sources):
            expired()
            assert read(job,p+".json")["ids"]==[r["id"] for r in rows+h]
            with np.load(parent_file(job,p+".npz")) as f: raw=panel(f)
            data={k:(s[16:len(rows)],s[-56:],u[:,1]) for k,(s,u,_) in raw.items()}
            a={k:chances(x,c,30,2) for k,(x,c,u) in data.items()}
            for i,(tag,title,candidate,base) in enumerate(cases):
                d=joint_delta(pos,tiny,data[candidate],data[base])
                l,r=lookup[fold,p,candidate],lookup[fold,p,base]
                diff=lambda k:float(l[k])-float(r[k])
                np.testing.assert_allclose([d["half"],d["micro"],d["fp"]],[diff("R30_half2048"),diff("R30_micro"),diff("R30_fp")],rtol=0,atol=1.e-11)
                d.update({k:diff(k) for k in FIELDS})
                if title in ("avg11-11","avg11-1211","1211-11","avg12-12"):
                    assert abs(d["half_common"])<1.e-12
                if title in ("avg11-avg12","1211-12","1112-11"):
                    assert abs(d["half"]-d["half_common"])<1.e-11
                d.update(sole=d["half_only_plus"]-d["half_only_minus"])
                by.append(dict(route=tag,comparison=title,product=p,fold=fold,**d))
                da=a[candidate]-a[base]
                y=a[candidate]*data[candidate][2][:,1]-a[base]*data[base][2][:,1]
                sums[:,i]+=np.stack([y,da*tiny,da*(~pos),da*pos],axis=1)
        item.append(sums/8)
        print(p,len(by),flush=True)
    df=pd.DataFrame(by)
    obs=np.concatenate(item)
    assert obs.shape==(506,len(cases),4)
    table("ids.csv",ident)
    table("keys.csv",[dict(route=a,comparison=b,arm=c,ref=d) for a,b,c,d in cases])
    np.save(OUT/"item.npy",obs)
    cols=list(d.keys())
    keys=["route","comparison"]
    g=df.groupby(keys+["fold"])
    across=g[cols].sum()
    for k in ("half_ratio","m14","m14_half","m14_cover","roc05_half"):
        across[k]=g[k].mean()
    prod=df.groupby(keys+["product"])[cols].mean()
    prod.to_csv(OUT/"delta_products.csv")
    across.to_csv(OUT/"delta_folds.csv")
    df.to_csv(OUT/"delta_by.csv",index=False)
    boot=np.concatenate(draws,axis=1).astype(float)@obs.reshape(len(obs),-1)
    ci=np.percentile(boot.reshape(4096,len(cases),4),[2.5,97.5],axis=0)
    out=[]
    for i,(route,title,_,_) in enumerate(cases):
        sub=across.loc[(route,title)]
        pp=prod.loc[(route,title)]
        z=dict(route=route,comparison=title,**sub.mean().to_dict())
        for k in ("half","half_ratio","m14_half","micro","fp","T_half2048","R30c_half2048","R30_half512"):
            col=sub[k]
            z[k+"_min"]=col.min()
            z[k+"_max"]=col.max()
            z[k+"_positive"]=int((col>1.e-9).sum())
            z[k+"_other"]=col.loc[1:].mean()
            z[k+"_products"]=int((pp[k]>1.e-9).sum())
        z["drop_low"]=z["half"]-pp.half.max()
        z["drop_high"]=z["half"]-pp.half.min()
        for j,k in enumerate(("half","micro","fp","tp")):
            assert abs(obs[:,i,j].sum()-z[k])<1.e-10
            z[k+"_lo"],z[k+"_hi"]=ci[:,i,j]
        out.append(z)
    table("delta.csv",out)
    dump_metrics([metric("DINO47a","R30",r["route"]+"."+r["comparison"],"delta_half",r["half"],"items","delta.csv") for r in out])
    save("summary.json",dict(inputs=parents(),cases=len(cases),rows=len(by),bootstrap="within product and label strata, seed 4701, 4096 draws",
         item="ids.csv x keys.csv x [half, micro, fp, tp]. Average exact paired change over eight support groups."))


if __name__=="__main__":
    main()
