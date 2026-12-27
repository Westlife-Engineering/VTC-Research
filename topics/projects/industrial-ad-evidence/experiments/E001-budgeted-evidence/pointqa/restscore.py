"""NL01c. Frozen bbox_2d on the remaining MF images. No pilot-driven filtering."""
from collections import Counter
import csv
from itertools import combinations
from pathlib import Path
import runpy

import numpy as np
from transformers import AutoTokenizer

from common import expired,parent_file,read_jsonl,save
from contrast.assets import directory
from geometrycheck.rules import describe,coords,evaluate as support
from multitask.grade import bootstrap,item
from multitask.panel import panel
from multitask.regions import union,areas
from multitask.release import BOX,load,SOURCES,TASKS
from multitask.vqa import ABC
from pointqa.box_read import PROMPT,CAP
from pointqa.boxrules import area,center,evaluate,fixed,parse_box
from pointqa.boxscore import MEASURES
from pointqa.read import ARMS
from pointqa.score import EXTRA
from reallocateqa.multiread import locations
from scorecard import dump_metrics,metric,parents,read,table

SEED=4703
DRAWS=8192
ACTIONS=(*EXTRA,*ARMS)
FIELDS=("mc","valid","joint",*MEASURES)
O="own.detail"


def location(q,b):
    gold=q["options"][ABC.index(q["answer"])]
    try:
        labels=[describe(t) for t in q["options"]]
    except AssertionError:
        return gold,"unknown"
    if not all(k=="frame" for k,z in labels):
        return gold,"nonframe"
    state,rect=coords(b)
    assert state=="ok"
    return gold,support(rect,labels[ABC.index(q["answer"])][1])["state"]


def join(runs,archive,prior):
    boxes=load("mmad_bbox.json",BOX)
    trial=read(archive)
    normal={x["id"]:x for x in read_jsonl(parent_file(archive,"multi.jsonl"))}
    tok=AutoTokenizer.from_pretrained(directory("7B"),local_files_only=True)
    cases=[]
    templates=set()
    for rid in runs:
        h=read(rid)
        mf=h["inputs"][2]
        part=read(mf)["part"]
        group=h.get("sources") or "0123"
        assert (part,group) in (("pilot","0123"),("rest","01"),("rest","23"))
        assert h["model"]==trial["model"]==read(mf)["model"]=="7B"
        assert h["panel"]==trial["panel"]==read(mf)["panel"]
        assert h["cap"]==CAP and h["prompt"]==PROMPT and h["arms"]==list(ARMS) and h["side"]==392
        raw=read_jsonl(parent_file(rid,"boxes.jsonl"))
        old={x["id"]:x for x in read_jsonl(parent_file(mf,"answers.jsonl"))}
        jobs=[r for r in panel(h["panel"],part,group) if r["status"]=="abnormal"]
        assert len(jobs)==h["n"]==(40 if part=="rest" else 16) and h["calls"]==len(jobs)*4
        for r,x in zip(jobs,raw,strict=True):
            expired()
            assert x["id"]==r["id"]
            f,w=old[r["id"]],normal[r["id"]]
            assert all(x[k]==f[k]==w[k] for k in ("image","visual","refvis","values"))
            assert r["sha256"]==x["image"] and r["reference_sha256"]==x["reference"]==f["normal"]==w["reference"]
            assert x["design"]==w["design"]==locations(x["values"])
            assert f["template"]==w["template"] and f["arms"]["mean"]==w["arms"]["mean"]
            assert f["questions"]==[q["id"] for q in r["questions"]]
            templates.add(x["template"])
            (j,q),=[(i,z) for i,z in enumerate(r["questions"]) if z["task"]==TASKS[2]]
            b=boxes[r["id"]]
            assert b["image_path"]==r["id"] and b["category"]==r["category"]
            W,H=b["width"],b["height"]
            rect=b["gt_boxes"]
            assert rect and all(0<=a<c<=W and 0<=k<l<=H for a,k,c,l in rect)
            truth=[(a/W,k/H,c/W,l/H) for a,k,c,l in rect]
            target,state=location(q,b)
            k=int(np.argmax(x["values"]))
            pred={a:("ok",fixed(pt),"","","",None,None) for a,pt in
                  zip(EXTRA,((.5,.5),((k%14+.5)/14,(k//14+.5)/14)),strict=True)}
            weights=np.array(areas(b),float)
            hot=x["design"]["own"]["hot"]
            m=dict(index=len(cases),part=part,id=r["id"],source=r["source"],category=r["category"],
                   label=q["answer"],target=target,support=state,nbox=len(rect),area=union(rect)/(W*H),
                   hot_coverage=weights[hot].sum()/weights.sum(),hot=str(hot))
            for a in ARMS:
                z=x["arms"][a]
                ref=(f if a in ("full","mean") else w)["arms"][a]
                assert all(z[l]==ref[l] for l in ("content","selected"))
                answer=item(q,ref["answers"][j],trial["tokens"])
                v=z["answer"]
                ids=v["tokens"]
                assert 0<len(ids)<=CAP and (ids[-1] in (151643,151645))==(v["stop"]=="eos")
                assert tok.decode(ids,skip_special_tokens=True)==v["raw"]
                text=tok.decode(ids[:-1] if v["stop"]=="eos" else ids,skip_special_tokens=False)
                status,box=parse_box(text,v["stop"])
                pred[a]=(status,box,text,len(ids),v["stop"],answer["hit"],answer["resp"])
            cases.append((m,truth,pred,r["image"]))
    assert len(templates)==1 and len(cases)==len({m["id"] for m,*_ in cases})==96
    assert Counter((m["source"],m["part"]) for m,*_ in cases)=={(s,p):n for s in SOURCES for p,n in (("pilot",4),("rest",20))}
    return cases


def linked(cases):
    out=[]
    for m,truth,p,path in cases:
        image={}
        for a in ACTIONS:
            status,box,text,tokens,stop,mc,response=p[a]
            h,g,i,j,k=evaluate(box,truth)
            image[a]=dict(**m,arm=a,status=status,box=str(box),center=str(center(box)),valid=int(box is not None),
                          pred_area=area(box),raw=text,tokens=tokens,stop=stop,choice=response,mc=mc,
                          hit=h,gap=g,iou=i,overlap=j,half=k,joint=None if mc is None else mc*h)
        out.append(image)
    return out


def describe_group(group,images):
    summaries=[];diff=[];flips=[]
    idx=bootstrap([im[O]["source"] for im in images])
    n=len(images)
    info=dict(group=group,n=n)
    cols={a:{k:np.asarray([im[a][k] for im in images]) for k in FIELDS if a in ARMS or k not in ("mc","joint")}
          for a in ACTIONS}
    for a,d in cols.items():
        ok=d["valid"]>0
        row=dict(**info,arm=a)
        for k,v in d.items():
            row[k]=np.mean(v) if k in ("gap","iou") else np.sum(v)
        row["bad_json"]=sum(im[a]["status"] in ("cap","non_json","schema","syntax") for im in images)
        row["empty"]=sum(im[a]["status"]=="empty" for im in images)
        row["invalid_geometry"]=sum(im[a]["status"] in ("reverse","range") for im in images)
        for k in ("gap","iou","hit","pred_area"):
            row[k+"_valid"]=np.mean([im[a][k] for im in images if im[a]["valid"]]) if ok.any() else None
        if a in ARMS:
            row["mc_only"]=row["mc"]-row["joint"]
            row["box_only"]=row["hit"]-row["joint"]
            row["neither"]=n-row["mc"]-row["hit"]+row["joint"]
        summaries.append(row)
    for a,b in combinations(ARMS,2):
        dm=cols[b]["mc"]-cols[a]["mc"]
        for k in FIELDS:
            delta=cols[b][k]-cols[a][k]
            f=np.mean if k in ("gap","iou") else np.sum
            lo,hi=np.quantile(f(delta[idx],1),[.025,.975])
            diff.append(dict(**info,base=a,arm=b,measure=k,delta=f(delta),lo=lo,hi=hi,
                up=(delta>1e-12).sum(),down=(delta< -1e-12).sum()))
            if k in ("hit","half","overlap"):
                for label in (-1,0,1):
                    changes=delta[dm==label]
                    flips.append(dict(**info,base=a,arm=b,measure=k,choice_change=label,
                        lost=(changes<0).sum(),same=(changes==0).sum(),gained=(changes>0).sum()))
    return summaries,diff,flips


def permutations(cases):
    # Reuse all four source-specific permutations across arms. Wrong expectation
    # averages all within-source mismatches without replacement at each target.
    rng=np.random.default_rng(SEED)
    output=[]
    cube=np.zeros((len(ACTIONS),DRAWS,len(MEASURES)))
    wrong=np.zeros((len(ACTIONS),len(MEASURES)))
    own=wrong.copy()
    for src in SOURCES:
        rows=[r for r in cases if r[0]["source"]==src]
        n=len(rows)
        assert n==20
        perm=np.argsort(rng.random((DRAWS,n)),axis=1)
        for ia,arm in enumerate(ACTIONS):
            mat=np.asarray([[evaluate(p[arm][1],truth) for m,truth,q,f in rows] for x,b,p,d in rows])
            direct=mat[np.arange(n),np.arange(n)].sum(0)
            own[ia]+=direct
            wrong[ia]+=(mat.sum((0,1))-direct)/(n-1)
            cube[ia]+=mat[np.arange(n),perm].sum(1)
    for ia,arm in enumerate(ACTIONS):
        for j,t in enumerate(MEASURES):
            f=len(cases) if t in ("gap","iou") else 1
            draws=cube[ia,:,j]/f
            value=own[ia,j]/f
            same_or_better=draws<=value+1e-12 if t=="gap" else draws>=value-1e-12
            output.append(dict(arm=arm,measure=t,observed=value,wrong=wrong[ia,j]/f,
                mean=draws.mean(),tail=(1+same_or_better.sum())/(1+DRAWS)))
    return output


def shifted(cases,images):
    result=[]
    for (m,truth,p,path),im in zip(cases,images,strict=True):
        if m["part"]!="rest":
            continue
        for base in ("full","mean","mirror.detail"):
            a,b=im[base],im[O]
            if a["hit"]==b["hit"]:
                continue
            miss=b if not b["hit"] else a
            result.append(dict(**m,base=base,change=b["hit"]-a["hit"],choice_change=b["mc"]-a["mc"],
                base_center=a["center"],own_center=b["center"],base_iou=a["iou"],own_iou=b["iou"],
                miss_valid=miss["valid"],miss_overlap=miss["overlap"],miss_gap=miss["gap"],
                within_grid=int(miss["gap"]<=1/14),truth=str(truth),image=path))
    return result


def main():
    r1,r2,pilot,nh,prior=parents()[:5]
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_pointqa.py"))
    for k in ("test_point","test_diagnostic","test_boxes"):
        tests[k]()
    cases=join([r1,r2,pilot],nh,prior)
    images=linked(cases)
    groups={"rest":lambda r:True,"small":lambda r:r["area"]<=.01,"larger":lambda r:r["area"]>.01,
            "multi":lambda r:r["nbox"]>1,"single":lambda r:r["nbox"]==1,"support":lambda r:r["support"]=="support",
            "other":lambda r:r["support"]!="support",**{s:lambda r,s=s:r["source"]==s for s in SOURCES}}
    rest=[r for r in images if r[O]["part"]=="rest"]
    scores=[];effects=[];flips=[];metrics=[]
    for group,criterion in [*groups.items(),("all",None),("pilot",None)]:
        expired()
        sub=[im for im in rest if criterion(im[O])] if criterion else [im for im in images if group=="all" or im[O]["part"]=="pilot"]
        if sub:
            s,e,f=describe_group(group,sub)
            scores+=s
            effects+=e
            flips+=f
    legacy={r["arm"]:r for r in csv.DictReader(parent_file(prior,"box.csv").open())}
    for row in scores:
        if row["group"]=="pilot":
            assert all(abs(float(legacy[row["arm"]][k])-row[k])<1e-12 for k in ("valid",*MEASURES))
        if row["group"]=="rest":
            for k in FIELDS:
                if k in row:
                    metrics.append(metric("mmad.box.rest","mmad",row["arm"],k,row[k],
                        "normalized" if k in ("gap","iou") else "images","box.csv"))
    table("box.csv",scores)
    table("images.csv",[v for im in images for v in im.values()])
    table("effects.csv",effects)
    table("flips.csv",flips)
    table("permutations.csv",permutations([v for v in cases if v[0]["part"]=="rest"]))
    table("shifts.csv",shifted(cases,images))
    dump_metrics(metrics)
    save("summary.json",dict(inputs=parents(),model="7B",tests=True,aligned=len(rest)*4,
        all=len(cases),pilot=16,rest=len(rest),seed=SEED,draws=DRAWS,bootstrap=4096,bootstrap_seed=2481,
        statuses=dict(Counter(im[a]["status"] for im in rest for a in ARMS)),
        support=dict(Counter(im[O]["support"] for im in rest)),clipped=sum(im[a]["stop"]=="cap" for im in rest for a in ARMS)))


if __name__=="__main__":
    main()
