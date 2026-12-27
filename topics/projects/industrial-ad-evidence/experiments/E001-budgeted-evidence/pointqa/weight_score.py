"""NL04. Compare matched masks, copy weighting, coordinates and overlap."""
import csv
from collections import Counter
from pathlib import Path
import runpy

import numpy as np
from transformers import AutoTokenizer

from common import expired,parent_file,read_jsonl,save
from contrast.assets import directory
from multitask.grade import bootstrap
from multitask.release import BOX,load,SOURCES
from pointqa.box_read import CAP,PROMPT
from pointqa.boxrules import area,center,evaluate,parse_box
from pointqa.weight import ARMS
from scorecard import dump_metrics,metric,parents,read,table

F,M,R="full","old.mean","old.repeat"
A,P,V,B,G,D=ARMS
ALL=(F,M,R,*ARMS)
COUNT=("valid","hit","overlap","half")
COLUMNS=("valid","hit","gap","iou","overlap","half","x","y","w","h","area","tokens")
PAIRS=((M,A),(R,G),(A,G),(A,P),(A,V),(A,B),(V,B),(P,B),(G,P),(G,V),(G,B),
       (G,D),(A,D),*((F,a) for a in ARMS))


def describe(raw,stop,truth):
    status,bb=parse_box(raw,stop)
    cx,cy=center(bb) or (None,None)
    hit,gap,iou,overlap,half=evaluate(bb,truth)
    return dict(raw=raw,stop=stop,status=status,valid=int(bb is not None),box=str(bb),
        hit=hit,gap=gap,iou=iou,overlap=overlap,half=half,x=(cx-.5)*14 if bb else None,
        y=(cy-.5)*14 if bb else None,w=(bb[2]-bb[0])*14 if bb else None,
        h=(bb[3]-bb[1])*14 if bb else None,area=area(bb) if bb else None)


def assemble(runs,reference):
    old={(r["id"],r["arm"]):r for r in csv.DictReader(parent_file(reference,"images.csv").open())}
    boxes=load("mmad_bbox.json",BOX)
    tokenizer=AutoTokenizer.from_pretrained(directory("7B"),local_files_only=True)
    results=[]
    lengths=[]
    for run in runs:
        h=read(run)
        assert h["n"]==40 and h["model"]=="7B" and h["prompt"]==PROMPT and h["cap"]==CAP
        assert h["calls"]==244 and tuple(h["arms"])==ARMS and h["inputs"][3]==reference
        prior=h["inputs"][2]
        assert prior in read(reference)["inputs"][:2]
        raw=read_jsonl(parent_file(prior,"boxes.jsonl"))
        new=read_jsonl(parent_file(run,"boxes.jsonl"))
        assert len(new)==len(raw)==40
        for i,(x,y) in enumerate(zip(new,raw,strict=True)):
            expired()
            assert all(x[k]==y[k] for k in ("id","image","reference","visual","refvis","repair",
                       "normal_repair","text","template"))
            assert tuple(x["arms"])==ARMS
            uid=x["id"]
            b=boxes[uid]
            w,hgt=b["width"],b["height"]
            truth=[(a/w,d/hgt,c/w,e/hgt) for a,d,c,e in b["gt_boxes"]]
            meta=old[uid,F]
            info=dict(id=uid,index=int(meta["index"]),source=meta["source"],category=meta["category"],
                      nbox=len(truth),truth_area=float(meta["truth_area"]))
            record={}
            for arm,legacy in ((F,"full"),(M,"mean"),(R,"dup.group")):
                prior_box=old[uid,legacy]
                q=describe(prior_box["raw"],prior_box["stop"],truth)
                assert all(str(q[k])==prior_box[k] for k in ("box","status"))
                assert all(abs(q[k]-float(prior_box[k]))<1e-12 if q[k] is not None else not prior_box[k]
                           for k in COLUMNS[:-1])
                record[arm]=dict(**info,arm=arm,k=int(prior_box["k"]),tokens=int(prior_box["tokens"]),**q)
            assert bool(x["replay"])==(i in (0,20))
            if x["replay"]:
                assert x["replay"]=={a:y["arms"][a]["answer"] for a in ("mean","dup.group")}
            for a,r in x["arms"].items():
                expected="mean" if a in (A,P,V,B) else "dup.group"
                assert r["base"]==expected
                assert all(r[k]==y["arms"][expected][k] for k in ("content","selected"))
                z=r["answer"]
                ids=z["tokens"]
                k=len(r["selected"])
                assert r["length"]==x["text"]+k and 0<x["prefix"]<x["text"]
                assert len(ids)==r["steps"]<=CAP and (ids[-1] in (151643,151645))==(z["stop"]=="eos")
                assert tokenizer.decode(ids,skip_special_tokens=True)==z["raw"]
                live=tokenizer.decode(ids[:-1] if z["stop"]=="eos" else ids,skip_special_tokens=False)
                record[a]=dict(**info,arm=a,k=k,tokens=len(ids),**describe(live,z["stop"],truth))
                lengths.append(dict(index=info["index"],arm=a,k=k,prefix=x["prefix"],
                    prompt=r["length"],decodes=len(ids)-1,last=r["length"]+len(ids)-1))
            results.append(record)
    assert len(results)==len({r[F]["id"] for r in results})==80
    assert Counter(r[F]["source"] for r in results)=={s:20 for s in SOURCES}
    table("images.csv",[q for r in results for q in r.values()])
    table("lengths.csv",lengths)
    return results


def compare(group,rows):
    values={(a,k):np.array([r[a][k] for r in rows],float) for a in ALL for k in COLUMNS}
    src=np.array([r[F]["source"] for r in rows])
    cache={}
    scores=[]
    effects=[]
    agreement=[]
    for a in ALL:
        q=dict(group=group,arm=a,n=len(rows),k=rows[0][a]["k"],
            distinct=len({r[a]["box"] for r in rows if r[a]["valid"]}),
            cap=sum(r[a]["stop"]=="cap" for r in rows))
        for k in COLUMNS:
            q[k]=(np.sum if k in COUNT else np.nanmean)(values[a,k])
        scores.append(q)

    def add(left,right,k,diff):
        ok=np.isfinite(diff)
        d=diff[ok]
        if not len(d):
            return
        key=ok.tobytes()
        if key not in cache:
            cache[key]=bootstrap(src[ok])
        f=np.sum if k in COUNT else np.mean
        lo,hi=np.quantile(f(d[cache[key]],axis=1),[.025,.975])
        effects.append(dict(group=group,base=left,arm=right,measure=k,n=len(d),delta=f(d),
            lo=lo,hi=hi,median=np.median(d),positive=(d>1e-10).sum(),negative=(d< -1e-10).sum(),
            tied=(abs(d)<=1e-10).sum()))

    for left,right in PAIRS:
        for k in COLUMNS:
            add(left,right,k,values[right,k]-values[left,k])
        good=[r for r in rows if r[left]["valid"] and r[right]["valid"]]
        agreement.append(dict(group=group,base=left,arm=right,n=len(rows),legal=len(good),
            same_text=sum(r[left]["raw"]==r[right]["raw"] for r in rows),
            same_box=sum(r[left]["box"]==r[right]["box"] for r in good),
            same_hit=sum(r[left]["hit"]==r[right]["hit"] for r in rows),
            mad_x=np.nanmean(abs(values[right,"x"]-values[left,"x"])),
            mad_y=np.nanmean(abs(values[right,"y"]-values[left,"y"]))))
    for k in COLUMNS:
        add("additive","interaction",k,(values[B,k]-values[P,k])-(values[V,k]-values[A,k]))
    # Is the copy output closer than the matched mean on each image, not just on average?
    for target,start,candidates in ((G,A,(P,V,B)),(A,G,(D,)),(F,A,(P,V,B,G))):
        def error(arm):
            return np.hypot(values[arm,"x"]-values[target,"x"],values[arm,"y"]-values[target,"y"])
        for a in candidates:
            add(start,a,"dist.to."+target,error(a)-error(start))
    return scores,effects,agreement


def main():
    r1,r2,ref=parents()
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_pointqa.py"))
    for k in ("test_boxes","test_anchors","test_weight","test_copy_attention"):
        tests[k]()
    rows=assemble((r1,r2),ref)
    grouped={"rest":rows,"common":[r for r in rows if all(v["valid"] for v in r.values())],
             "single":[r for r in rows if r[F]["nbox"]==1],"small":[r for r in rows if r[F]["truth_area"]<=.01]}
    grouped.update({s:[r for r in rows if r[F]["source"]==s] for s in SOURCES})
    scores=[];effects=[];agreement=[];metrics=[]
    for g,d in grouped.items():
        expired()
        s,e,t=compare(g,d)
        scores.extend(s)
        effects.extend(e)
        agreement.extend(t)
    for r in scores:
        if r["group"]=="rest":
            for k in ("hit","iou","valid","x","y"):
                metrics.append(metric("mmad.weight","mmad",r["arm"],k,r[k],
                    "images" if k in COUNT else "grid" if k in ("x","y") else "normalized","box.csv"))
    table("agreement.csv",agreement)
    table("box.csv",scores)
    table("effects.csv",effects)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=parents(),model="7B",n=len(rows),tests=True,seed=2481,bootstrap=4096,
        groups={g:len(d) for g,d in grouped.items()},replay=8,aligned=480,
        status=dict(Counter(r[k]["status"] for r in rows for k in ARMS))))


if __name__=="__main__":
    main()
