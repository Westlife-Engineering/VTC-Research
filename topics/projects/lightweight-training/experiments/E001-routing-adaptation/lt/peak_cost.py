"""Audit A12's observed learning speed and the cost of A12b stopping rules."""
import argparse
import csv
import json
import math
import os
from statistics import median
from pathlib import Path
import sys
import time

from .locks import ROOT, digest
from .records import EXP, REGISTER, new, read
from .score_io import check
from .peak_plot import COLUMNS, RATES, STEPS, validate
from . import fit_read as fr, schedule_train as st

PLAN = "26c6113133abb8740a1b6caa0775fb05985763071af94816e7dcab487f96ace3"
SELECT = "e12bdd2165ea95b83c35418a13bcc5994cc70e580ef24a8b920d3494090dc857"
SCREEN = "d7d5fb1c63b23f2e9c0c8a9202c8eb69377da4f15b1bf27c617cc25ca5ce0683"
ORDER = ("base","slow","fast")


def path_for(losses, rule):
    """Longest necessary prefix per rate, queried evaluations, and chosen rate."""
    check(set(losses)=={(m,t) for m in ORDER for t in STEPS}, "grid")
    check(all(math.isfinite(x) and x>=0 for x in losses.values()), "loss")
    def best(subset, t):
        return min(subset, key=lambda m:(losses[m,t],ORDER.index(m)))
    if rule=="center":
        return {"base":384}, [], "base"
    if rule=="full":
        return {m:384 for m in ORDER}, [(m,384) for m in ORDER], best(ORDER,384)
    if rule in ("top1_96","top1_192"):
        at=int(rule.split("_")[1])
        pick=best(ORDER,at)
        return {m:(384 if m==pick else at) for m in ORDER}, [(m,at) for m in ORDER], pick
    check(rule in ("top2_96","stages"), "unknown screening rule")
    two=sorted(ORDER,key=lambda m:losses[m,96])[:2]
    end=384 if rule=="top2_96" else 192
    pick=best(two,end)
    steps={m:(384 if m==pick else end if m in two else 96) for m in ORDER}
    return steps, [(m,96) for m in ORDER]+[(m,end) for m in two], pick


def reached(point, anchor):
    qa=int(point["visible_singles"])>=int(anchor["visible_singles"])
    joint=(qa and int(point["visible_vis_alarm"])>=int(anchor["visible_vis_alarm"])
           and all(int(point[k])<=int(anchor[k]) for k in ("normal_vis_alarm","invisible_vis_alarm")))
    return dict(ce=float(point["ce"])<=float(anchor["ce"]), triples=qa, joint=joint)


def table(folder,meta,name):
    f=folder/(name+".csv")
    check(digest(f)==meta["outputs"][f.name],"changed "+name)
    with f.open() as inp:
        return list(csv.DictReader(inp))


def duration(d):
    ex=read(d/"exit.json")
    rec=read(REGISTER/(d.name+".json"))
    check(0 < ex["seconds"] <= 1800 and math.isclose(rec["gpu_hours"]*3600,ex["seconds"],
          abs_tol=.01), "process time")
    return ex["seconds"]


def load_train(a,s,m,src):
    rows=[src[m,t] for t in STEPS]
    p=ROOT/"runs"/rows[-1]["parent"]
    c,e=fr.receipt(p,"train")
    check(c["arch"]==a and c["seed"]==42 and c["lr"]==RATES[m]
          and c.get("schedule","constant")==s and c["deterministic"],"training config")
    check(digest(p/"updates.jsonl")==e["updates.jsonl"]["sha256"],"step digest")
    info=read(p/"result.json")
    updates=list(map(json.loads,(p/"updates.jsonl").read_bytes().splitlines()))
    expected=st.rates(dict(c,schedule=s),384)
    check(len(updates)==384 and all(u["step"]==i and
          math.isclose(u["lr"],rate,rel_tol=1e-12,abs_tol=1e-18) and
          0<u["seconds"]<1800 for i,(u,rate) in enumerate(zip(updates,expected,strict=True),1)),
          "step sequence")
    elapsed=math.fsum(u["seconds"] for u in updates)
    total=duration(p)
    check(0<elapsed<=info["optimizer_s"]+.1<=total+.1,"training time")
    history={}
    eval_s={}
    for t,r in zip(STEPS,rows,strict=True):
        fn=f"step-{t:05d}.pt"
        h,file=fr.weight(p/fn,c["label"],a,t)
        check(h==r["weights"],"different weights "+c["label"]+str(t))
        d=ROOT/"runs"/r["run"]
        cfg,_=fr.receipt(d,"eval")
        check(cfg["label"]==r["label"] and digest(d/"evidence.json")==r["evidence"]
              and digest(d/"config.json")==r["config"] and cfg["init_sha256"]==r["checkpoint_sha256"]
              and Path(cfg["init"])==ROOT/"runs"/r["parent"]/fn,"source")
        if r["parent"]!=p.name:
            check((s,m,t)==("constant","base",96),"different trajectory")
            q=ROOT/"runs"/r["parent"]
            owner=read(q/"config.json")["label"]
            alt,other=fr.weight(q/fn,owner,a,t)
            check(alt==h and other==r["checkpoint_sha256"],"historical prefix")
            history[q.name]=duration(q)
        else:
            check(file==r["checkpoint_sha256"],"file")
        predictions=read(d/"result.json")["predictions"]
        historical=4032 if t==96 else 10944
        expected_n=historical if r["study"]=="A6" else 2304
        check(predictions==int(r["predictions"])==expected_n,"actual inference count")
        eval_s[t]=duration(d)
    return dict(run=p.name,label=c["label"],train_s=total,step_s=elapsed,hits=info["cache_hits"],
                writes=info["cache_writes"],updates=updates,eval_s=eval_s,history=history)


def audit(selection, screening):
    sm=read(selection/"summary.json")
    bm=read(screening/"summary.json")
    check(digest(selection/"summary.json")==SELECT==bm["source"] and
          digest(screening/"summary.json")==SCREEN and sm["stage"]==bm["stage"]=="select",
          "wrong stage or source")
    metrics=table(selection,sm,"metrics")
    sources=table(selection,sm,"sources")
    training=table(selection,sm,"training")
    grid=table(selection,sm,"grid")
    vals,picks=validate(training,metrics,grid)
    def idx(rows):
        d={(r["arch"],r["schedule"],r["mode"],int(r["step"])):r for r in rows}
        check(len(rows)==len(d)==36 and set(d)==set(vals),"coverage")
        return d
    data=idx(metrics)
    src=idx(sources)
    check(len({r["run"] for r in sources})==36, "duplicate eval")
    screen=table(screening,bm,"choices")
    budget={(r["arch"],r["schedule"],r["rule"]):r for r in screen}
    check(len(budget)==len(screen)==24, "screen rules")
    speed=[]; records=[]; rules=[]; past={}; curves=[]
    for a,s in COLUMNS:
        group={(m,t):src[a,s,m,t] for m in RATES for t in STEPS}
        losses={(m,t):vals[a,s,m,t][1] for m,t in group}
        runs={}
        for m in ORDER:
            run=load_train(a,s,m,group)
            runs[m]=run
            past.update(run["history"])
            count=sum(int(group[m,t]["reused"]) for t in STEPS)
            reused=s=="constant" or m=="base"
            check(count==3*int(reused),"physical reuse")
            records.append(dict(arch=a,schedule=s,mode=m,train=run["label"],run=run["run"],
                 train_s=run["train_s"],step_s=run["step_s"],cache_writes=run["writes"],
                 cache_hits=run["hits"],eval_s=math.fsum(run["eval_s"].values()),
                 eval_questions=sum(int(group[m,t]["predictions"]) for t in STEPS),
                 reused=int(reused),selected_step=next((t for t in STEPS if (a,s,m,t) in picks),"")))
            for t in STEPS:
                block=run["updates"][:t]
                curves.append(dict(arch=a,schedule=s,mode=m,step=t,objects=t*8,questions=t*24,
                    nonzero=sum(u["lr"]>0 for u in block),
                    train_step_s=math.fsum(u["seconds"] for u in block),
                    select_run=group[m,t]["run"],select_gpu_s=run["eval_s"][t],
                    selection_questions=1728,replayed_questions=int(group[m,t]["predictions"])-1728,
                    measured_ce=losses[m,t],visible_triples=data[a,s,m,t]["visible_singles"]))
            for anchor_step in (192,384):
                anchor=data[a,"constant","base",anchor_step]
                first={}
                for t in STEPS:
                    hit=reached(data[a,s,m,t],anchor)
                    for q,ok in hit.items():
                        if ok and q not in first:
                            first[q]=t
                for q in hit:
                    t=first.get(q)
                    speed.append(dict(arch=a,schedule=s,mode=m,anchor=anchor_step,target=q,step=t or "",
                        objects=8*t if t else "",questions=24*t if t else "",
                        step_s=math.fsum(u["seconds"] for u in run["updates"][:t]) if t else ""))
        for rule in ("center","top1_96","top1_192","stages","top2_96","full"):
            prefixes,queries,pick=path_for(losses,rule)
            r=budget[a,s,rule]
            total=sum(prefixes.values())
            nonzero=sum(u["lr"]>0 for m,t in prefixes.items() for u in runs[m]["updates"][:t])
            check(r["mode"]==pick and total==int(r["updates"]) and nonzero==int(r["nonzero"])
                  and len(queries)==int(r["selection_calls"]) and len(queries)*1728==int(r["selection_questions"])
                  and math.isclose(losses[pick,384],float(r["terminal_ce"]),abs_tol=1e-9),"budget drift")
            optimization=math.fsum(u["seconds"] for m,t in prefixes.items() for u in runs[m]["updates"][:t])
            evaluations=math.fsum(runs[m]["eval_s"][t] for m,t in queries)
            rules.append(dict(arch=a,schedule=s,rule=rule,chosen=pick,steps=total,nonzero=nonzero,
                questions=24*total,selection_calls=len(queries),train_step_s=optimization,
                eval_gpu_s=evaluations,estimated_s=optimization+evaluations,
                physical_eval_questions=sum(int(group[m,t]["predictions"]) for m,t in queries)))
    check(len({r["run"] for r in records})==12 and len(past)==2,"physical training runs")
    for r in rules:
        pool=[z["select_gpu_s"] for z in curves if z["arch"]==r["arch"] and z["replayed_questions"]==576]
        check(len(pool)==15,"missing equal-work evaluations")
        r["typical_eval_s"]=median(pool)
        r["equal_eval_estimated_s"]=r["train_step_s"]+r["selection_calls"]*median(pool)
    return dict(trajectories=records,speed=speed,frontier=curves,screen=rules),past


def main():
    p=argparse.ArgumentParser()
    for flag in ("selection","screening","out"):
        p.add_argument("--"+flag,required=True,type=Path)
    x=p.parse_args()
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="" and
          digest(EXP/"records/PEAK-COST.md")==PLAN,"CPU or plan")
    for d in (x.selection,x.screening,x.out):
        check(d.resolve()==d and d.parent==ROOT/"scores","directory")
    check(not x.out.exists(),"new output only")
    timer=time.monotonic()
    grouped,past=audit(x.selection,x.screening)
    x.out.mkdir()
    hashes={}
    for name,values in grouped.items():
        f=x.out/(name+".csv")
        with f.open("x",newline="") as out:
            w=csv.DictWriter(out,fieldnames=list(values[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(values)
        hashes[f.name]=digest(f)
    new(x.out/"summary.json",dict(command=sys.argv,selection=SELECT,screening=SCREEN,
        historical_prefixes=past,plan=PLAN,elapsed_s=time.monotonic()-timer,
        modules={name:digest(EXP/f"lt/{name}.py") for name in
                 ("peak_cost","peak_plot","schedule_train","fit_read")},outputs=hashes))
    print(x.out,digest(x.out/"summary.json"))


if __name__ == "__main__":
    main()
