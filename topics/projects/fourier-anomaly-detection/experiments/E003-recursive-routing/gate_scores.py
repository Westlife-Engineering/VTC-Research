"""Score only. A routing signal has no LM readout, token budget or selected set."""
from __future__ import annotations
from collections import Counter,defaultdict
from pathlib import Path
import math
import sys
import numpy as np
from study import get,info,sha,manifest,path_for
import paired as p
from gate_replay import P61,MERGER,old
from tables import output,ci,expose

SIGS=("p","m","h","s")
ORIGINAL=(P61,MERGER,"ag",old.LOW_FIXED,old.UP_BASE)
BINARY=tuple("b6_"+b+"_bin" for b in SIGS)
METRICS=tuple(p.LIMIT)+("macro_auroc",)


def data_sources(state,ids):
    found=defaultdict(dict)
    skipped=Counter()
    for tag,wanted in (("R01",ORIGINAL),("G06",BINARY)):
        root,f,s,paths=info(tag)
        assert root.name in state["parents"] and s["receipt"]==state["receipts"][tag]
        assert f["samples"]==state["samples"]
        for row in p.records(paths):
            sid,a=row["id"],row["arm"]
            assert sid in ids
            if a not in wanted:
                skipped[a]+=1
                continue
            assert sid not in found[a] and row["role"]==ids[sid]["role"]
            assert row["sha256"]==ids[sid]["sha256"] and row["k"]==192
            score=row["score"]
            assert math.isfinite(score) and score==row["yes"]-row["no"]
            found[a][sid]=score
            if a in BINARY:
                v=row["signals"]["PKB0131"]
                assert math.isfinite(v) and (v>=old.RISK_THRESHOLD)==(row["branch"]=="H")
                found["PKB_"+a.split("_")[1]][sid]=v
            if a=="ag":
                assert 0<=row["r"]<=1
                found["percentile"][sid]=row["r"]
    assert set(found)==set([*ORIGINAL,*BINARY,"percentile"]+["PKB_"+a for a in SIGS])
    for values in found.values():
        assert values.keys()==ids.keys()
    return found,skipped


def endpoint_rates(rows,cal,observed,ra,rc):
    w=p.weights(rows,ra)[0][:p.BASE]
    wc=p.weights(cal,rc)[0][:p.BASE]
    y=np.array([r["label"] for r in rows],bool)
    t=np.array([r["tiny"] for r in rows],bool)
    masks=[t,y,~y]
    pop=np.stack([w[:,m].sum(1) for m in masks],axis=1)
    scores={};alerts={};cuts={}
    for name,vals in observed.items():
        x=np.array([vals[r["id"]] for r in rows])
        z=np.array([vals[r["id"]] for r in cal])
        cut=p.thresholds(z,wc)
        assert np.isfinite(cut).all()
        alarm=x[None,:]>cut[:,None]
        alerts[name]=alarm[0]
        n=np.stack([(alarm[:,m]*w[:,m]).sum(1) for m in masks],axis=1)
        au,valid=p.auc(x,y,w)
        scores[name]=(np.column_stack([n,np.nan_to_num(au)]),np.column_stack([pop,valid]))
        cuts[name]=dict(cut=p.interval(cut),n_cal=len(cal),equal_cal=int((cut[0]==z).sum()),
                        over_cal=int((cut[0]<z).sum()),tied_A=int((x==cut[0]).sum()))
    return scores,cuts,masks,alerts


def analyze(ids,obs,comparisons):
    ra,rc=[np.random.default_rng(seed) for seed in np.random.SeedSequence(p.SEED).spawn(2)]
    groups=p.bucket(sorted(ids.values(),key=lambda r:r["id"]),lambda r:(*p.product(r),r["role"]))
    quality=[];pairs=[];cuts=[];products=[]
    for ds in sorted({key[0] for key in groups}):
        by_prod=[];flips=defaultdict(Counter)
        for key in sorted(groups):
            if key[0]!=ds or key[2]!="A":
                continue
            label=key[1]
            rows=groups[key]
            numbers,critical,masks,alarms=endpoint_rates(rows,groups[(ds,label,"calibration")],obs,ra,rc)
            by_prod.append(numbers)
            for a,v in critical.items():
                cuts.append(dict(dataset=ds,product=label,arm=a,**v))
                n,d=numbers[a]
                products.append(dict(dataset=ds,product=label,arm=a,numerator=n[0].tolist(),
                                   denominator=d[0].tolist()))
            for a,b in comparisons:
                for m,mask in zip(p.LIMIT,masks,strict=True):
                    earlier=alarms[b][mask]; later=alarms[a][mask]
                    good=earlier&~later if m=="fpr" else ~earlier&later
                    flips[a,b,m].update(n=int(mask.sum()),rescued=int(good.sum()),
                                         lost=int(((earlier!=later)&~good).sum()))
        rates={}
        for a in obs:
            n=sum(v[a][0] for v in by_prod)
            d=sum(v[a][1] for v in by_prod)
            rates[a]=100*p.divide(n,d)
            quality.append(dict(dataset=ds,arm=a,
                                **{m:p.interval(rates[a][:,j]) for j,m in enumerate(METRICS)},
                                denominator=dict(zip(METRICS,d[0].astype(int).tolist())),
                                numerator=dict(zip(METRICS,n[0].tolist()))))
        for a,b in comparisons:
            d=rates[a]-rates[b]
            pairs.append(dict(dataset=ds,candidate=a,reference=b,
                              **{m:p.interval(d[:,j]) for j,m in enumerate(METRICS)},
                              transitions={m:dict(flips[a,b,m]) for m in p.LIMIT}))
    return dict(diagnostic_only=True,metrics=METRICS,rates=quality,contrasts=pairs,
                thresholds=cuts,products=products,seed=p.SEED,resamples=p.REPS)


def comparison_list():
    result=[("PKB_"+s,a) for s in SIGS for a in [f"b6_{s}_bin",P61,old.LOW_FIXED,old.UP_BASE]]
    result.extend([("PKB_p","PKB_h"),("PKB_p","PKB_s"),("PKB_p","PKB_m"),
                   ("PKB_h","PKB_s"),("PKB_m","percentile"),("percentile","ag"),
                   ("percentile",P61),("PKB_m",MERGER)])
    return result


def check_quality(summary,parent):
    q={(r["dataset"],r["arm"]):r for r in parent["quality"]}
    count=0
    for r in summary["rates"]:
        key=r["dataset"],r["arm"]
        if key not in q:
            continue
        for m in METRICS:
            assert r["denominator"][m]==q[key]["denominator"][m]
            for k,v in r[m].items():
                assert v==q[key][m][k] or abs(v-q[key][m][k])<1e-10
            count+=1
    return count


def main(file):
    state=get(file);cfg=state["config"]
    assert cfg["pred"]==["R01","G06"] and cfg["parents"]==["R01","G06","S06"]
    assert state["samples"]=={r:sha(manifest(r)) for r in ("A","calibration")}
    ids=p.manifests(manifest("A"),manifest("calibration"))
    obs,skip=data_sources(state,ids)
    result=analyze(ids,obs,comparison_list())
    parent=path_for("S06","out/summary.json")
    checks=check_quality(result,get(parent))
    assert checks==2*len(METRICS)*(len(ORIGINAL)+len(BINARY))
    folder=file.parent/"out";folder.mkdir()
    p.write(folder/"summary.json",result)
    output(folder,"signals",(dict(dataset=r["dataset"],arm=r["arm"],
            **ci(r,METRICS),**{"n_"+m:r["denominator"][m] for m in METRICS})
            for r in result["rates"]))
    output(folder,"contrasts",(dict(dataset=r["dataset"],candidate=r["candidate"],
            reference=r["reference"],**ci(r,METRICS),**expose(r,"transitions",p.LIMIT))
            for r in result["contrasts"]))
    p.write(folder/"audit.json",dict(quality_checks=checks,ignored=dict(skip),s06=sha(parent),
            receipts=state["receipts"],outputs={p.name:sha(p) for p in folder.iterdir()}))
    print(checks,"original endpoints matched",len(result["contrasts"]),"diagnostic pairs")


if __name__=="__main__":
    main(Path(sys.argv[1]))
