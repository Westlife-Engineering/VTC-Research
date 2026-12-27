"""D53d. Condition on the time-only policies and quantify changes in alarms and regions."""
import numpy as np
from common import parent_file,save
from contrast.score import P
from accelerated.tail import bootstrap
from evidence.verify import groups
from nativerange.compare import draws,evaluate
from nativerange.dense import TARGET
from nativerange.events import RULES,OUTCOMES
from nativerange.interleave import MENU,OLD,NEW
from nativerange.reprice import choose
from productmix.upper import load_csv
from scorecard import parents,read,table


def main():
    price,audit,events=parents()[:3]
    lock=read(price)
    info=read(audit)
    assert info["source"]==lock["source"] and info["uuid"]==lock["uuid"]
    cfg=read(events)
    assert cfg["sources"]==read(lock["source"])["jobs"]
    keys=lock["keys"]
    assert keys==[r.name for r in MENU]
    rows=[];arrays=[]
    for p in P:
        dev=groups(p)[0][16:]
        assert read(events,p+".json")["ids"]==[v["id"] for v in dev]
        rows+=dev
        arrays.append(np.load(parent_file(events,p+".npy")))
    u=bootstrap(rows).astype(float)
    flags=np.array([[v["product"]==p for v in rows] for p in P])
    weights=draws(audit,keys,rows)
    z=np.concatenate(arrays,axis=3)
    idx=[cfg["keys"].index(OLD if k==NEW.name else k) for k in keys]
    data=z[:,:,idx]
    ref=data[:,:,keys.index(TARGET.name)]
    base=weights[keys.index(TARGET.name)]
    real={v["arm"]:v for v in load_csv(audit,"macro")}
    changes=[];quality=[];detail=[]
    for selector,plans in lock["plans"].items():
        _,rerun=choose(weights,selector)
        assert rerun.keys()==plans.keys()
        for name,policy in plans.items():
            np.testing.assert_allclose(policy,rerun[name],atol=1e-9,rtol=0)
            if selector!="both" and name in keys:
                continue
            alt=np.einsum("aij,a->ij",weights,policy)
            gap=base-alt
            lo,hi=np.percentile(u@gap.mean(1)/len(rows),[2.5,97.5])
            changes.append(dict(selector=selector,name=name,target=base.mean(),alternative=alt.mean(),
                           gap=gap.mean(),lo=lo,hi=hi,forward=gap[:,0].mean(),reverse=gap[:,1].mean()))
            obs=np.einsum("fraij,a->frij",data,policy)
            if name in keys:
                vals=dict(zip(OUTCOMES,obs[0,0].sum(0),strict=True))
                for field,live in (("tp","tp"),("fp","fp"),("micro","micro"),("half","half2048"),("cover","capture2048")):
                    np.testing.assert_allclose(vals[field],float(real[name][live]),rtol=0,atol=1.e-9)
            for j,rule in enumerate(RULES):
                ix=np.arange(8)
                for scope,mask in (("all",ix>=0),("original",ix==0),("others",ix>0)):
                    main=scope=="all" and selector=="both"
                    d,panel=evaluate(name,ref[:,j],obs[:,j],mask,u if main else None,flags)
                    quality.append(dict(selector=selector,rule=rule,scope=scope,**d))
                    if main:
                        detail.extend(dict(rule=rule,**x) for x in panel)
    table("revised.csv",quality)
    table("revised_products.csv",detail)
    table("revised_times.csv",changes)
    save("summary.json",dict(price=price,audit=audit,events=events,keys=keys,target=TARGET.name,
         note="Wider 700 index checked in first bank only. Other supports share dense scores and geometry. No R30 timing."))


if __name__=="__main__":
    main()
