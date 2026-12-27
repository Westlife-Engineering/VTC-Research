"""MU02 post-stratification. Verify the geometry lock and all MU01 localization results."""
import csv
import json
import numpy as np
from common import parent_file,read_jsonl,save,sha
from geometrycheck.freeze import rebuild
from geometrycheck.rules import describe
from identical.freeze import restore
from identical.grade import aggregate,contrast
from identical.read import ARMS
from multitask.grade import item,bootstrap
from scorecard import parents,read,table,dump_metrics,metric

LETTERS="ABCD"
FROZEN="a50963be76fbd8fbaa2a60174a4ebc02de1e87e38ce05c8eedf28a636be9a140"


def lock(frozen,run):
    info=read(run)
    assert info["parent"]==frozen and info["locked"]==FROZEN
    assert sha(parent_file(run,"locked.jsonl").read_bytes())==FROZEN
    data=read_jsonl(parent_file(run,"locked.jsonl"))
    again=[unit for unit,_,_ in rebuild(frozen)]
    assert data==json.loads(json.dumps(again))
    return {row["uid"]:row for row in data}


def individual(pair,geo,out,arm,tokens):
    score=np.zeros((2,2))
    hits=np.zeros((2,2),bool)
    meanings=[[None,None],[None,None]]
    acceptable=0
    conflicts=0
    options=pair["views"][0]["options"]
    for i,record in enumerate(out["cases"]):
        for t,r in enumerate(record["arms"][arm]["answers"]):
            view=pair["views"][t]
            truth=view["targets"][i]
            other=view["targets"][1-i]
            y=item(dict(options=view["options"],answer=truth),r,tokens)
            hits[i,t]=y["hit"]
            score[i,t]=r["scores"][LETTERS.index(truth)]-r["scores"][LETTERS.index(other)]
            if y["valid"]:
                choice=view["options"][LETTERS.index(y["resp"])]
                at=options.index(choice)
                meanings[i][t]=describe(choice)[1]
                if geo["summary"]["frame"]:
                    state=geo["sides"][i]["verdicts"][at]["state"]
                    acceptable+=int(state=="support")
                    conflicts+=int(state=="opposed")
    d=score.mean(0)
    # Independently check compact metrics from MU01.
    base=contrast(pair,out,arm,tokens)
    for k,u in dict(hits=hits.sum(),four=hits.all(),both=hits.all(axis=0).sum(),sep=(d>0).sum(),
                    sepboth=(d>0).all(),robust=(score>0).all(),evidence=d.mean(),weak=d.min()).items():
        assert u==base[k]
    anchors=[geo["anchors"][LETTERS.index(name)][1] for name in pair["views"][0]["targets"]]
    active=[i for i in (0,1) if None not in (anchors[0][i],anchors[1][i]) and anchors[0][i]!=anchors[1][i]]
    movement=[]
    if geo["summary"]["frame"] and active:
        for left,right in zip(*meanings,strict=True):
            if left is None or right is None or any(None in (left[k],right[k]) for k in active):
                movement.append(0)
                continue
            v=[(right[k]-left[k])*(anchors[1][k]-anchors[0][k]) for k in active]
            movement.append(1 if min(v)>0 else -1 if max(v)<0 else 0)
    return dict(**base,negative=int((d<0).all()),negrobust=int((score<0).all()),
        geo_yes=acceptable,geo_no=conflicts,forward_both=int(movement==[1,1]),
        reverse_both=int(movement==[-1,-1]),flip_order=int(d[0]*d[1]<0))


def read_model(frozen,geo,rid,files):
    prior=read(rid)
    assert prior["n"]==129 and prior["inputs"]==files
    model=prior["model"]
    result=[]
    summaries=[]
    seen=set()
    for job,part in zip(files,("pilot","rest"),strict=True):
        cfg=read(job)
        assert cfg["model"]==model and cfg["part"]==part and cfg["frozen"]==frozen
        assert cfg["arms"]==list(ARMS) and cfg["side"]==392 and cfg["cap"]==8
        rows=restore(frozen,part)
        assert len(rows)==cfg["n"]
        records=read_jsonl(parent_file(job,"cases.jsonl"))
        for (pair,_),out in zip(rows,records,strict=True):
            assert pair["uid"]==out["uid"]
            if pair["task"]!="loc":
                continue
            unit=geo[pair["uid"]]
            assert pair["uid"] not in seen and pair["images"]==unit["images"]
            seen.add(pair["uid"])
            a,b=out["cases"]
            assert all(a[k]==b[k] for k in ("ids","positions","template"))
            assert [a["image"],b["image"]]==pair["digests"]
            assert a["visual"]!=b["visual"]
            m={arm:individual(pair,unit,out,arm,cfg["tokens"]) for arm in ARMS}
            summaries.append((pair,m,0))
            result.append((unit["summary"],m))
    assert seen==set(geo)
    prior_rows=[v for v in csv.DictReader(parent_file(rid,"reading.csv").open()) if v["task"]=="loc"]
    assert len(prior_rows)==len(ARMS)
    for rec in prior_rows:
        assert rec["model"]==model and int(rec["n"])==len(geo)
        check=aggregate(summaries,rec["arm"])
        for k,v in rec.items():
            if k not in ("model","arm","n","task"):
                assert float(check[k])==float(v),(model,k,v,check[k])
    return model,result


def groups(d):
    yield "all"
    yield "raw" if d["raw"] else "permuted"
    yield "multi" if d["multi"] else "single_box"
    yield "phase."+d["phase"]
    yield "move."+d["direction"]
    for k in ("frame","core","unique","edge","thirds"):
        if d[k]:
            yield k
    if d["core"]:
        yield "core."+("multi" if d["multi"] else "single")
        yield "core."+("raw" if d["raw"] else "permuted")
        yield "core."+d["source"]
    else:
        yield "other"
    if d["frame"]:
        yield "frame."+d["source"]
        yield "frame."+("multi" if d["multi"] else "single")
        if not d["core"]:
            yield "frame.other"


def summarize(model,rows):
    overview=[]
    paired=[]
    single=[]
    for d,m in rows:
        for arm,stats in m.items():
            single.append(dict(model=model,arm=arm,rank=d["rank"],**stats))
    for key in sorted({k for d,m in rows for k in groups(d)}):
        block=[(d,m) for d,m in rows if key in groups(d)]
        resample=bootstrap([d["source"] for d,m in block])
        n=len(block)
        def vals(arm,k):
            return np.array([m[arm][k] for d,m in block])
        for a in ARMS:
            values=aggregate([(d,m,0) for d,m in block],a)
            lo,hi=np.quantile(vals(a,"evidence")[resample].mean(1),[.025,.975])
            overview.append(dict(model=model,group=key,arm=a,n=n,images=n*2,queries=n*4,
                   frame_pairs=sum(d["frame"] for d,m in block),multi=sum(d["multi"] for d,m in block),
                   raw=sum(d["raw"] for d,m in block),**values,ev_low=lo,ev_high=hi))
        if key not in ("all","frame","phase.support","phase.opposed","move.forward","core","core.multi",
                        "core.single","frame.other","unique","core.raw","edge","thirds"):
            continue
        for a,b in (("mean","full"),("mean2","full"),("grid","full"),("mean","tiled"),
                    ("mean","grid"),("post","mean"),("full","tiled")):
            for k in ("evidence","sepboth","four","hits","robust","forward_both"):
                delta=vals(a,k)-vals(b,k)
                samples=delta[resample]
                obs=delta.mean() if k=="evidence" else delta.sum()
                lo,hi=np.quantile(samples.mean(1) if k=="evidence" else samples.sum(1),[.025,.975])
                paired.append(dict(model=model,group=key,arm=a,ref=b,measure=k,n=n,
                     delta=obs,up=(delta>0).sum(),down=(delta<0).sum(),lo=lo,hi=hi))
    return single,overview,paired


def main():
    frozen,cursor,three,seven,p3,r3,p7,r7=parents()
    geo=lock(frozen,cursor)
    records=[]
    measures=[]
    deltas=[]
    for score,files,expected in ((three,[p3,r3],"3B"),(seven,[p7,r7],"7B")):
        model,rows=read_model(frozen,geo,score,files)
        assert model==expected
        evidence,overview,paired=summarize(model,rows)
        records.extend(evidence)
        measures.extend(overview)
        deltas.extend(paired)
    table("detail.csv",records)
    table("groups.csv",measures)
    table("paired.csv",deltas)
    dump_metrics([metric("MU02.core","mmad",r["model"]+"."+r["arm"],"paired_positive",r["sepboth"],"count","groups.csv")
          for r in measures if r["group"]=="core"])
    save("summary.json",dict(inputs=parents(),items=40,images=80,models=["3B","7B"],lock=FROZEN,
         variants=list(ARMS),checks=14,draws=4096,seed=2481))


if __name__=="__main__":
    main()
