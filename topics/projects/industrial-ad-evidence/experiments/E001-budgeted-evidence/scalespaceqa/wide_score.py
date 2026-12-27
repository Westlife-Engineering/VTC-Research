"""MY01b. Natural width vs 49 projected rows across the full MU01 development panel."""
from collections import Counter
from pathlib import Path
import runpy

import numpy as np
from common import expired,parent_file,read_jsonl,save
from identical.freeze import LIMIT
from identical.grade import aggregate
from multitask.grade import bootstrap
from scalespaceqa.grid import WIDE
from scalespaceqa.score import collect,match
from scorecard import dump_metrics,metric,parents,read,table

S,M,H="s196.p196","s392.p392","s784.p784"
F,G,T="full","full784","s784.p196"
PAIRS=(("native",G,F),("native",F,S),("native",G,S),("pool",H,G),("pool",M,F),
       ("fixed",H,M),("fixed",M,S),("fixed",H,S),("coordinate",H,T),("content",T,S),
       ("cross",H,F),("cross",M,G))


def verify_again(job,pilot):
    old=read_jsonl(parent_file(pilot,"cases.jsonl"))
    new=read_jsonl(parent_file(job,"cases.jsonl"))
    assert len(old)==24 and len(new)==129
    out=[]
    for x,y in zip(old,new[:24],strict=True):
        assert x["uid"]==y["uid"]
        for i,(a,b) in enumerate(zip(x["cases"],y["cases"],strict=True)):
            assert a["image"]==b["image"]
            for k in WIDE:
                if k==G:
                    continue
                p,q=a["arms"][k],b["arms"][k]
                assert p["coords"]==q["coords"] and p["selected"]==q["selected"]
                out.append(dict(uid=x["uid"],image=i,arm=k,content=int(p["content"]==q["content"]),
                                **match(p["answers"],q["answers"])))
    return out


def levels(vals):
    rows=Counter()
    for x in vals:
        assert x["robust"]<=x["sepboth"]
        # Robust only uses two candidates. Strict real answers include all alternatives.
        rows["direction_only"]+=int(x["sepboth"] and not x["robust"])
        rows["robust_miss"]+=int(x["robust"] and not x["four"])
        rows["four_outside"]+=int(x["four"] and not x["robust"])
        rows["four_no_direction"]+=int(x["four"] and not x["sepboth"])
    return dict(rows)


def grade(part,task,group):
    labels=[d["task"]+"/"+d["source"] for d,m,z in group]
    ix=bootstrap(labels)
    info=dict(part=part,task=task,n=len(group),strata=len(set(labels)),
              singleton=sum(n==1 for n in Counter(labels).values()),
              exact_order=sum(d["same_order"] for d,m,z in group))
    stats=[]
    for a in WIDE:
        vals=[m[a] for d,m,z in group]
        stats.append(dict(**info,arm=a,**aggregate(group,a),**levels(vals)))
    effects=[]
    for k in ("evidence","weak","bias","order_shift","hits","sepboth","robust","four","both","other"):
        data={a:np.array([m[a][k] for d,m,z in group],float) for a in WIDE}
        reducer=np.mean if k in ("evidence","weak","bias","order_shift") else np.sum
        def record(kind,a,b,diff):
            draws=reducer(diff[ix],axis=1)
            lo,hi=np.quantile(draws,[.025,.975])
            effects.append(dict(**info,kind=kind,arm=a,ref=b,measure=k,delta=reducer(diff),lo=lo,hi=hi,
                up=int((diff>1e-12).sum()),down=int((diff< -1e-12).sum()),zero=int((np.abs(diff)<=1e-12).sum())))
        for kind,a,b in PAIRS:
            record(kind,a,b,data[a]-data[b])
        # Pooling plus the changed visual-layout density, conditional on native scale.
        record("interaction","784","392",(data[H]-data[G])-(data[M]-data[F]))
    return stats,effects


def summarize_checks(checks):
    return dict(n=len(checks)*2,content_exact=sum(c["content"] for c in checks),
                exact=sum(c["exact_records"] for c in checks),scores=sum(c["exact_scores"] for c in checks),
                tokens=sum(c["exact_tokens"] for c in checks),max_abs=max(c["max_abs"] for c in checks))


def main():
    job,pilot=parents()[:2]
    runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_scalespaceqa.py"))["test_spans"]()
    jobs,checks,work=collect(job,WIDE)
    again=verify_again(job,pilot)
    assert len(checks)==516 and len(work)==1548 and len(again)==240
    table("replication.csv",checks)
    table("pilot.csv",again)
    table("passes.csv",work)
    table("pairs.csv",[dict(uid=d["uid"],task=d["task"],source=d["source"],category=d["category"],
        pilot=d["pilot"],original=d["same_order"],arm=a,**m[a]) for d,m,z in jobs for a in WIDE])
    rows=[];effects=[];metrics=[];budget=[];slices=[]
    for part in ("rest","all","pilot"):
        sub=[v for v in jobs if part=="all" or v[0]["pilot"]==(part=="pilot")]
        assert len(sub)==dict(rest=105,all=129,pilot=24)[part]
        for task in ("all",*LIMIT):
            expired()
            g=[v for v in sub if task in ("all",v[0]["task"])]
            if not g:
                continue
            a,m=grade(part,task,g)
            rows+=a
            effects+=m
            for src in sorted(set(d["source"] for d,b,z in g)):
                s=[v for v in g if v[0]["source"]==src]
                for arm in WIDE:
                    slices.append(dict(part=part,task=task,source=src,n=len(s),arm=arm,**aggregate(s,arm)))
        keys={d["uid"] for d,m,z in sub}
        for arm in WIDE:
            w=[r for r in work if r["uid"] in keys and r["arm"]==arm]
            assert len(w)==2*len(keys)
            cfg={k:w[0][k] for k in ("arm","side","span","k","patches","projected","compose")}
            budget.append(dict(part=part,**cfg,n=len(w),prefills=len(w),decodes=sum(x["steps"]-1 for x in w),
                **{k:sum(x[k] for x in w) for k in ("text","prefill","tokens","cap","repairs")}))
    for item in rows:
        for k in ("sepboth","robust","four","evidence"):
            metrics.append(metric("mmad.my01b."+item["part"]+"."+item["task"],"mmad",item["arm"],k,
                                  item[k],"logit" if k=="evidence" else "pairs","reading.csv"))
    table("reading.csv",rows)
    table("effects.csv",effects)
    table("cost.csv",budget)
    table("sources.csv",slices)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=parents(),n=len(jobs),model="7B",tests=True,seed=2481,
        bootstrap=4096,strata="task/source",counts=read(job)["counts"],prior=summarize_checks(checks),
        pilot=summarize_checks(again),repairs=sum(z for d,m,z in jobs)))


if __name__=="__main__":
    main()
