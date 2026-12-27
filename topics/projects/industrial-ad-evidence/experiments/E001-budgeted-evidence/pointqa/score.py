"""NL01. Free pointing versus original choice accuracy, paired by image hash."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import runpy

import numpy as np
from transformers import AutoTokenizer

from common import parent_file,read_jsonl,save
from contrast.assets import directory
from multitask.grade import item
from multitask.regions import union
from multitask.release import BOX,load,SOURCES
from multitask.vqa import ABC
from pointqa.read import ARMS,CAP,PROMPT,jobs
from pointqa.rules import diagnostic,grade,null,parse,scale
from reallocateqa.multiread import locations
from scorecard import dump_metrics,metric,parents,read,table

POINTS=("strict","loose","first")
EXTRA=("center","b16")


def matched(raw,mf,nh):
    h=read(raw)
    assert h["inputs"][2]==mf and h["model"]==read(mf)["model"]==read(nh)["model"]=="7B"
    assert h["panel"]==read(nh)["panel"]==read(mf)["panel"]
    assert h["side"]==392 and h["arms"]==list(ARMS) and h["calls"]==64
    assert h["prompt"]==PROMPT and h["cap"]==CAP
    inputs=jobs(h["panel"])
    predicted=read_jsonl(parent_file(raw,"points.jsonl"))
    wanted={r["id"] for r in inputs}
    base={u["id"]:u for u in read_jsonl(parent_file(mf,"answers.jsonl")) if u["id"] in wanted}
    many={u["id"]:u for u in read_jsonl(parent_file(nh,"multi.jsonl")) if u["id"] in wanted}
    assert len(inputs)==len(base)==len(many)==len(wanted)==h["n"]==16
    assert Counter(r["source"] for r in inputs)=={s:4 for s in SOURCES}
    assert len({u["template"] for u in predicted})==1
    keys=read(mf)["tokens"]
    assert keys==read(nh)["tokens"]
    tok=AutoTokenizer.from_pretrained(directory("7B"),local_files_only=True)
    annotations=load("mmad_bbox.json",BOX)
    data=[];answers=[]
    for i,(r,x) in enumerate(zip(inputs,predicted,strict=True)):
        assert r["id"]==x["id"]
        f,w=base[r["id"]],many[r["id"]]
        assert all(w[k]==f[k]==x[k] for k in ("image","visual","refvis","values"))
        assert x["image"]==r["sha256"] and w["reference"]==r["reference_sha256"]==x["reference"]==f["normal"]
        assert w["design"]==x["design"]==locations(x["values"])
        assert w["template"]==f["template"] and w["arms"]["mean"]==f["arms"]["mean"]
        assert f["questions"]==[q["id"] for q in r["questions"]]
        (j,q),=[(k,t) for k,t in enumerate(r["questions"]) if t["task"]=="Defect Localization"]
        b=annotations[r["id"]]
        assert b["image_path"]==r["id"] and b["category"]==r["category"]
        W,H=b["width"],b["height"]
        boxes=b["gt_boxes"]
        assert boxes and all(0<=a<c<=W and 0<=d<e<=H for a,d,c,e in boxes)
        norm=[(a/W,d/H,c/W,e/H) for a,d,c,e in boxes]
        meta=dict(index=i,id=r["id"],source=r["source"],category=r["category"],nbox=len(boxes),
                  area=union(boxes)/(W*H),label=q["answer"],target=q["options"][ABC.index(q["answer"])])
        k=int(np.argmax(x["values"]))
        pts={"center":(.5,.5),"b16":((k%14+.5)/14,(k//14+.5)/14)}
        mc={}
        for arm in ARMS:
            value=x["arms"][arm]
            anchor=(f if arm in ("mean","full") else w)["arms"][arm]
            assert all(anchor[a]==value[a] for a in ("content","selected"))
            mc[arm]=item(q,anchor["answers"][j],keys)
            a=value["answer"]
            assert 0<len(a["tokens"])<=CAP
            assert (a["tokens"][-1] in (151643,151645))==(a["stop"]=="eos")
            assert tok.decode(a["tokens"],skip_special_tokens=True)==a["raw"]
            live=tok.decode(a["tokens"][:-1] if a["stop"]=="eos" else a["tokens"],skip_special_tokens=False)
            shape,first=diagnostic(live,a["stop"])
            point={mode:parse(live,a["stop"],mode=="loose") for mode in POINTS[:2]}
            point["first"]=first
            for mode,xy in point.items():
                pts[mode,arm]=scale(xy)
            answers.append(dict(**meta,arm=arm,mc=mc[arm]["hit"],answer=mc[arm]["resp"],stop=a["stop"],
                tokens=len(a["tokens"]),shape=shape,fenced=live.strip().startswith(chr(96)*3),raw=live,
                **{mode:str(xy) for mode,xy in point.items()}))
        data.append((meta,norm,pts,mc))
    return data,answers


def score(data,key):
    groups=[m["source"] for m,*_ in data]
    size=len(groups)
    xy=[p[key] for m,b,p,c in data]
    info=dict(mode="control",arm=key) if key in EXTRA else dict(mode=key[0],arm=key[1])
    matrix=np.array([[grade(q,b) for m,b,p,c in data] for q in xy])
    valid=np.asarray([q is not None for q in xy])
    row=dict(**info,n=size,valid=int(valid.sum()),unique=len(set(xy)-{None}),
        center196=sum(p==scale((196,196)) for p in xy))
    details=[]
    hit=np.diag(matrix[:,:,0]).astype(int)
    gap=np.diag(matrix[:,:,1])
    if key not in EXTRA:
        mc=np.array([t[-1][key[1]]["hit"] for t in data])
        row.update(mc=int(mc.sum()),both=int((mc&hit).sum()),mc_only=int((mc>hit).sum()),
                   point_only=int((hit>mc).sum()),neither=int(((mc+hit)==0).sum()))
    row.update(valid_gap=gap[valid].mean() if valid.any() else None,
               valid_hit=hit[valid].mean() if valid.any() else None)
    for i,(m,b,p,c) in enumerate(data):
        u,v=xy[i] or (None,None)
        details.append(dict(**m,**info,x=u,y=v,valid=bool(valid[i]),hit=hit[i],gap=gap[i],
                            mc=c[key[1]]["hit"] if key not in EXTRA else None))
    for name,arr in (("hit",matrix[:,:,0]),("gap",matrix[:,:,1])):
        factor=size if name=="gap" else 1
        actual=float(np.trace(arr)/factor)
        every=null(arr,groups)/factor
        wrong=null(arr,groups,False)/factor
        assert (len(every),len(wrong))==(24**4,9**4)
        worse=(every<=actual+1e-12) if name=="gap" else (every>=actual-1e-12)
        row.update({name:actual,name+"_wrong":wrong.mean(),name+"_all":every.mean(),name+"_tail":worse.mean(),
                    name+"_wrong_min":wrong.min(),name+"_wrong_max":wrong.max()})
    return row,details


def flips(data):
    out=[]
    for mode in POINTS:
        for a,b in combinations(ARMS,2):
            counts=Counter()
            for m,z,p,c in data:
                dh=grade(p[mode,b],z)[0]-grade(p[mode,a],z)[0]
                dm=c[b]["hit"]-c[a]["hit"]
                counts[(dm,dh)]+=1
            for dm in (-1,0,1):
                out.append(dict(mode=mode,base=a,arm=b,choice_change=dm,
                    lost=counts[dm,-1],same=counts[dm,0],gained=counts[dm,1]))
    return out


def main():
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_pointqa.py"))
    tests["test_point"]()
    tests["test_diagnostic"]()
    data,answers=matched(*parents()[:3])
    output=[];details=[];metrics=[]
    for key in (*EXTRA,*((m,a) for m in POINTS for a in ARMS)):
        row,items=score(data,key)
        output.append(row)
        details.extend(items)
        for name in ("hit","gap","valid"):
            metrics.append(metric("mmad.point."+row["mode"],"mmad",row["arm"],name,row[name],
                                  "normalized" if name=="gap" else "images","point.csv"))
    table("point.csv",output)
    table("images.csv",details)
    table("flips.csv",flips(data))
    table("answers.csv",answers)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=parents(),tests=True,model="7B",n=len(data),shapes=dict(Counter(q["shape"] for q in answers)),
        fenced=sum(q["fenced"] for q in answers),clipped=sum(q["stop"]=="cap" for q in answers),
        aligned=len(answers),multi=sum(m["nbox"]>1 for m,*_ in data),uniform=np.mean([m["area"] for m,*_ in data]),
        all_permutations=24**4,derangements=9**4))


if __name__=="__main__":
    main()
