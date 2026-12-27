"""D66a. Recompute the rank law by counting blockers, then bootstrap matched workpieces."""
import numpy as np
import pandas as pd
from common import OUT,expired,parent_file,save
from contrast.score import P
from learnallocation.audit import scoring,prob
from learnallocation.score import files,choices
from scorecard import parents,read,table


def reference(source,p,n,truth,arms):
    answer=[]
    with np.load(parent_file(source,p+".npz")) as f:
        for name in arms:
            s=f[name+".s"]
            q=f[name+".q"][:,1]
            a=prob(s[16:16+n],s[-56:],2)
            answer.append(np.column_stack([a*q[:,1],a*truth["tiny"],a*~truth["pos"]]))
    return answer


def main():
    score,fit,space,source,*stages=parents()
    records=pd.read_csv(parent_file(score,"half.csv"))
    arms=["carry.294x4.98x4","carry.392x1.98x7"]
    names=read(fit)["names"]
    checks=0
    contrast=[];exposure=[];details=[]
    for p in P:
        for fold,stage in enumerate(stages):
            expired()
            data=files(source,p,fold)
            n=len(data["pos"])
            assert read(stage,p+".json")["ids"][16:16+n]==[v["id"] for v in read(source,p+".json")["ids"]]
            long,short=reference(stage,p,n,data,arms)
            with np.load(parent_file(space,f"{p}-{fold}.truth.npz")) as f:
                pk=f["peak1"]>0
                cover=f["mask1"]>1.e-10
                flip=(f["mask0"]<.5-1.e-10)&(f["mask0"]+f["mask1"]>=.5-1.e-10)
                majority=f["mask1"]>=.5-1.e-10
            for rep in ("mean","phase"):
                for h in (0,1):
                    ix,plans=choices(fit,p,fold,rep,h,names)
                    rows=records[(records["product"]==p)&(records.fold==fold)&(records.rep==rep)&(records.side==h)]
                    lookup={(r["loc"],r["plan"]):r for r in rows.to_dict("records")}
                    for w in ("98","196","392"):
                        plans["fixed."+w]=np.full(len(ix)+56,w=="392",bool)
                    out={k:scoring(data,rep,ix,act,k,lookup) for k,act in plans.items()}
                    checks+=len(out)
                    tiny=data["tiny"][ix]; pos=data["pos"][ix]
                    forms=("",)
                    for mode in ("quota","online"):
                        base,random,strat=out[mode+".space"]
                        for target,other in [("random_query",random),("strat_query",strat),
                                             ("shuffle",out[mode+".shuffle"][0]),("maximum",out[mode+".maximum"][0]),
                                             ("temperature",out[mode+".temperature"][0]),("raw",out[mode+".raw"][0]),
                                             ("fixed196",out["fixed.196"][0]),("stage294",long[ix]),("stage392",short[ix])]:
                            for j,k in enumerate(ix):
                                contrast.append(dict(rep=rep,mode=mode,comparison=target,product=p,fold=fold,
                                     item=k,kind="tiny" if tiny[j] else "large" if pos[j] else "normal",
                                     half=base[j,0]-other[j,0],micro=base[j,1]-other[j,1],fp=base[j,2]-other[j,2]))
                    act=plans["quota.space"]
                    vals=[data[rep+str(k)+".s"] for k in (98,392)]
                    values=np.stack([(z-z[:16].max())/z[:16].std() for z in vals],1)
                    bank=np.where(act[-56:],values[-56:,1],values[-56:,0])
                    q=np.stack([data[rep+str(k)+".vh"][ix,1] for k in (98,392)],1)
                    a=prob(values[16+ix],bank,2)
                    gain=np.diff(q*a,axis=1).ravel()
                    if tiny.any():
                        choose=act[:-56]
                        change=(choose-choose[tiny].mean())*gain
                        assert abs(change.sum()-lookup["vh","quota.space"]["strat_gain"])<1.e-9
                        for target,test in (("peak",pk),("any",cover),("majority",majority),("crossing",flip)):
                            for y in (0,1):
                                sub=(test[ix]==y)&tiny
                                g=gain[sub]
                                exposure.append(dict(product=p,fold=fold,rep=rep,target=target,yes=y,n=sub.sum(),
                                   paid=(choose&sub).sum(),up=g.clip(0).sum(),down=(-g).clip(0).sum(),
                                   gain=g.sum(),pure=(q[sub,1]-q[sub,0]).sum(),contributed=change[sub].sum()))
    df=pd.DataFrame(contrast)
    fields=["rep","mode","comparison"]
    by=df.groupby(fields+["product","fold"])[["half","micro","fp"]].sum().reset_index()
    by.groupby(fields+["product"]).mean(numeric_only=True).drop(columns="fold").reset_index().to_csv(OUT/"paired-products.csv",index=False)
    df.groupby(fields+["product","kind","item"])[["half","micro","fp"]].mean().to_csv(OUT/"item.csv")
    combo=[]
    rng=np.random.default_rng(6601)
    cohort=df[["product","kind","item"]].drop_duplicates().reset_index(drop=True)
    assert len(cohort)==506
    boot=np.zeros((4096,506))
    for _,subset in cohort.groupby(["product","kind"]):
        n=len(subset)
        boot[:,subset.index]=rng.multinomial(n,np.full(n,1/n),size=len(boot))
    for key,part in df.groupby(fields):
        mean=part.groupby(["product","kind","item"],as_index=False)[["half","micro","fp"]].mean()
        aligned=cohort.merge(mean,validate="1:1",sort=False)
        row=dict(zip(fields,key))
        for col in ("half","micro","fp"):
            x=aligned[col].to_numpy()
            row[col]=x.sum()
            row[col+"_lo"],row[col+"_hi"]=np.quantile(boot@x,[.025,.975])
        row["products_up"]=(aligned.groupby("product").half.sum()>0).sum()
        row["folds_up"]=(part.groupby("fold").half.sum()>0).sum()
        combo.append(row)
    table("paired.csv",combo)
    raw=pd.DataFrame(exposure)
    keys=["rep","target","yes"]
    raw.groupby(keys).sum(numeric_only=True).drop(columns="fold").div(8).reset_index().to_csv(OUT/"exposure.csv",index=False)
    table("exposure-full.csv",exposure)
    save("summary.json",dict(inputs=parents(),seed=6601,repeats=4096,checks=checks,cohort=len(cohort)))


if __name__=="__main__":
    main()
