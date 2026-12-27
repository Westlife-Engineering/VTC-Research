"""D53c. Apply pre-priced randomized and nearest native comparisons to held choices."""
import numpy as np
from common import expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from accelerated.tail import bootstrap
from frontier.mixture import mass
from nativerange.dense import TARGET
from nativerange.events import RULES,RAWS,OUTCOMES
from nativerange.timepair import plan
from nativerange.visibility import check as visibility
from productmix.upper import load_csv
from scorecard import parents,read,table,metric,dump_metrics

COLUMNS=("micro","tp","fp","half","pure","circle","half512","cover","macro_micro","macro_half","macro_fp")


def draws(audit,keys,items):
    log=load_csv(audit,"all")
    arrays=[]
    for k in keys:
        matches=[r for r in log if r["arm"]==k]
        assert [r["id"] for r in matches]==[r["id"] for r in items]
        arrays.append([[float(r["forward"]),float(r["reverse"])] for r in matches])
    return np.asarray(arrays)


def choices(keys,log,items,prices):
    out=[];cfg={}
    for rate in (None,.01,.05):
        case="observed" if rate is None else f"{rate:.2f}"
        rows,plans=plan(log,keys,mass(items,rate),case)
        if rate is None:
            for k,v in prices["plans"].items():
                np.testing.assert_allclose(v,plans[k],atol=1e-9,rtol=0)
            assert plans.keys()==prices["plans"].keys()
            plans=prices["plans"]
        cfg.update({(case,k):v for k,v in plans.items() if rate is None or k not in keys or k==TARGET.name})
        out.extend(r for r in rows if r["selector"]=="both")
    return cfg,out


def evaluate(name,ea,eb,mask,weights,flags):
    # ea is the candidate, eb the comparator. Entries include paired donor laws.
    subset=mask.sum()
    assert 0<subset<=8
    scores=eb[mask].mean(0)
    delta=ea[mask].mean(0)-scores
    fields={k:j for j,k in enumerate(OUTCOMES)}
    row=dict(name=name,**dict(zip(OUTCOMES,scores.sum(0))))
    for k in RAWS:
        row["d_"+k]=delta[:,fields[k]].sum()
    np.testing.assert_allclose(row["d_half"],row["common_half"]+row["left_half"]-row["right_half"],atol=1e-9,rtol=0)
    for k in ("micro","fp","tp","half"):
        np.testing.assert_allclose(row["d_"+k],row[k+"_up"]-row[k+"_down"],atol=1e-9,rtol=0)
    a=(ea[mask]-eb[mask]).sum(1)
    change=a[:,fields["half"]]
    row.update(half_min=change.min(),half_max=change.max(),half_wins=int((change>1.e-9).sum()))
    if weights is not None:
        b=weights@delta[:,[fields[k] for k in COLUMNS]]
        for k,(lo,hi) in zip(COLUMNS,np.percentile(b,[2.5,97.5],axis=0).T,strict=True):
            row.update({k+"_lo":lo,k+"_hi":hi})
    by=[]
    for p,take in zip(P,flags,strict=True):
        a=delta[take].sum(0)
        base=scores[take].sum(0)
        by.append(dict(product=p,name=name,**{k:base[j] for j,k in enumerate(OUTCOMES)},
                       **{"d_"+k:a[fields[k]] for k in RAWS}))
    row.update(positive_products=sum(v["d_half"]>1.e-9 for v in by),
               worst5=row["d_half"]-max(v["d_half"] for v in by))
    return row,by


def main():
    price,audit,events=parents()[:3]
    lock=read(price)
    assert lock["source"]==read(audit)["source"]
    assert lock["uuid"]==read(audit)["uuid"]
    cfg=read(events)
    keys=cfg["keys"]
    assert keys==lock["keys"] and list(OUTCOMES)==cfg["fields"]
    assert read(lock["source"])["jobs"]==cfg["sources"]
    rows=[];arrays=[]
    for p in P:
        dev=groups(p)[0][16:]
        assert read(events,p+".json")["ids"]==[v["id"] for v in dev]
        rows+=dev
        arrays.append(np.load(parent_file(events,p+".npy")))
    data=np.concatenate(arrays,axis=3)
    assert data.shape==(8,3,len(keys),506,len(OUTCOMES))
    flags=np.array([[v["product"]==p for v in rows] for p in P])
    u=bootstrap(rows).astype(float)
    items=[dict(id=v["id"],product=v["product"],positive=int(v["label"])) for v in rows]
    times=draws(audit,keys,items)
    chosen,prices=choices(keys,times,items,lock)
    table("profiles.csv",prices)
    visibility(cfg,lock["plans"])
    current=keys.index(TARGET.name)
    ref=data[:,:,current]
    output=[];by=[];details=[];clock=[]
    real={v["arm"]:v for v in load_csv(audit,"macro")}
    for (scenario,k),mix in chosen.items():
        expired()
        obs=np.einsum("fraij,a->frij",data,np.array(mix))
        if k in keys and scenario=="observed":
            v=real[k]
            check=dict(zip(OUTCOMES,obs[0,0].sum(0)))
            for a,b in dict(tp="tp",micro="micro",fp="fp",half="half2048",half512="half512",hit="joint2048",
                            cover="capture2048").items():
                np.testing.assert_allclose(check[a],float(v[b]),atol=1.e-9,rtol=0)
        for j,rule in enumerate(RULES):
            if scenario=="observed":
                for f,a in enumerate(obs[:,j]):
                    details.append(dict(name=k,rule=rule,fold=f,**dict(zip(OUTCOMES,a.sum(0)))))
            ix=np.arange(8)
            for scope,mask in (("original",ix==0),("all",ix>=0),("others",ix>0)):
                main=scope=="all" and scenario=="observed"
                d,panel=evaluate(k,ref[:,j],obs[:,j],mask,u if main else None,flags)
                output.append(dict(scenario=scenario,rule=rule,scope=scope,**d))
                if main:
                    by.extend(dict(rule=rule,**row) for row in panel)
        if scenario=="observed":
            base=times[current]
            alt=np.einsum("aij,a->ij",times,mix)
            gap=(base-alt).mean(1)
            v=u@gap/len(rows)
            lo,hi=np.percentile(v,[2.5,97.5])
            clock.append(dict(name=k,reference=base.mean(),control=alt.mean(),delta=gap.mean(),lo=lo,hi=hi,
                forward=(base-alt)[:,0].mean(),reverse=(base-alt)[:,1].mean()))
    for name,records in dict(comparison=output,products=by,folds=details,time_delta=clock).items():
        table(name+".csv",records)
    dump_metrics([metric("DINO53c","six-dev",v["name"],"R30_half",v["half"],"items","comparison.csv")
        for v in output if v["scope"]=="all" and v["rule"]=="R30" and v["scenario"]=="observed"])
    save("summary.json",dict(price=price,events=events,audit=audit,target=TARGET.name,arms=len(chosen),
        baseline="Per-row named alternative. d_ and flip metrics compare compressed B11 minus alternative.",
        uncertainty="4096 resamples by product and outcome. Averaged once per item across 8 banks. Fixed timing weights and calibration candidate pools.",
        note="Only T16 with original eight has measured time. Profiles adjust time, not quality mass. R, Rc change calibrated alarm and costs."))

if __name__=="__main__":
    main()
