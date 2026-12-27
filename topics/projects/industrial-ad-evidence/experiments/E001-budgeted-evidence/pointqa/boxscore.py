"""NL01b. Match pixel and visual hashes to NL01, score the new box contract."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import runpy
import numpy as np
from transformers import AutoTokenizer

from common import parent_file,read_jsonl,save
from contrast.assets import directory
from pointqa.box_read import PROMPT,CAP
from pointqa.boxrules import area,center,evaluate,fixed,parse_box
from pointqa.read import ARMS
from pointqa.rules import null
from pointqa.score import EXTRA,matched
from scorecard import dump_metrics,metric,parents,read,table

MEASURES=("hit","gap","iou","overlap","half")


def load(raw,prior,mf,nh):
    data,_=matched(prior,mf,nh)
    h=read(raw)
    assert h["inputs"][2:5]==[mf,nh,prior]
    assert h["arms"]==list(ARMS) and h["calls"]==64 and h["n"]==16
    assert h["cap"]==CAP and h["prompt"]==PROMPT and h["side"]==392
    samples=read_jsonl(parent_file(raw,"boxes.jsonl"))
    points=read_jsonl(parent_file(prior,"points.jsonl"))
    assert len({x["template"] for x in samples})==1
    tok=AutoTokenizer.from_pretrained(directory("7B"),local_files_only=True)
    out=[]
    for x,y,(m,b,p,mc) in zip(samples,points,data,strict=True):
        assert x["id"]==m["id"]
        assert all(x[k]==y[k] for k in ("id","image","reference","design","values","visual","refvis","repair","normal_repair"))
        boxes={a:("ok",fixed(p[a]),"",0,"") for a in EXTRA}
        for a in ARMS:
            u,v=x["arms"][a],y["arms"][a]
            assert u["content"]==v["content"] and u["selected"]==v["selected"]
            r=u["answer"]
            assert 0<len(r["tokens"])<=CAP
            assert (r["tokens"][-1] in (151643,151645))==(r["stop"]=="eos")
            assert tok.decode(r["tokens"],skip_special_tokens=True)==r["raw"]
            text=tok.decode(r["tokens"][:-1] if r["stop"]=="eos" else r["tokens"],skip_special_tokens=False)
            status,box=parse_box(text,r["stop"])
            boxes[a]=(status,box,text,len(r["tokens"]),r["stop"])
        out.append((m,b,boxes,mc))
    return out


def report(data,a):
    groups=[x["source"] for x,b,p,c in data]
    boxes=[p[a][1] for m,b,p,c in data]
    valid=np.asarray([b is not None for b in boxes])
    scores=np.asarray([[evaluate(pred,b) for m,b,p,c in data] for pred in boxes])
    meta=dict(arm=a,n=len(data),valid=int(valid.sum()),unique=len(set(boxes)-{None}),
              area_valid=np.mean([area(b) for b in boxes if b is not None]) if valid.any() else None)
    statuses=Counter(p[a][0] for m,b,p,c in data)
    for key in ("cap","non_json","schema","syntax","range","reverse","empty","ok"):
        meta[key]=statuses[key]
    rows=[];perms=[]
    for i,(m,b,p,c) in enumerate(data):
        status,box,text,tokens,stop=p[a]
        rows.append(dict(**m,arm=a,status=status,raw=text,tokens=tokens,stop=stop,
            mc=c[a]["hit"] if a in ARMS else None,choice=c[a]["resp"] if a in ARMS else None,
            fenced=text.strip().startswith(chr(96)*3),box=str(box),center=str(center(box)),pred_area=area(box),
            **dict(zip(MEASURES,scores[i,i,:],strict=True))))
    for k,t in enumerate(MEASURES):
        mat=scores[:,:,k]
        f=len(data) if t in ("gap","iou") else 1
        own=np.trace(mat)/f
        meta[t]=own
        meta[t+"_valid"]=np.diag(mat)[valid].mean() if valid.any() else None
        rnd=null(mat,groups,True)/f
        wrong=null(mat,groups,False)/f
        assert (len(rnd),len(wrong))==(24**4,9**4)
        tail=(rnd<=own+1e-12) if t=="gap" else (rnd>=own-1e-12)
        perms.append(dict(arm=a,measure=t,own=own,wrong=wrong.mean(),wrong_min=wrong.min(),wrong_max=wrong.max(),
                          all_mean=rnd.mean(),tail=tail.mean()))
    if a in ARMS:
        hits=np.diag(scores[:,:,0]).astype(int)
        mc=np.array([c[a]["hit"] for m,b,p,c in data])
        meta.update(mc=mc.sum(),both=(hits&mc).sum(),mc_only=(mc>hits).sum(),box_only=(hits>mc).sum(),
                    neither=((hits+mc)==0).sum())
    return meta,rows,perms


def main():
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_pointqa.py"))
    for k in ("test_point","test_diagnostic","test_boxes"):
        tests[k]()
    data=load(*parents()[:4])
    scores=[];images=[];perms=[];metrics=[];changes=[]
    for arm in (*EXTRA,*ARMS):
        s,r,p=report(data,arm)
        scores.append(s)
        images.extend(r)
        perms.extend(p)
        for k in (*MEASURES,"valid"):
            metrics.append(metric("mmad.box","mmad",arm,k,s[k],"normalized" if k in ("gap","iou") else "images","box.csv"))
    for a,b in combinations(ARMS,2):
        for k in ("hit","overlap","half"):
            counts=Counter()
            for left,right in zip([r for r in images if r["arm"]==a],[r for r in images if r["arm"]==b],strict=True):
                assert left["id"]==right["id"]
                counts[right["mc"]-left["mc"],int(right[k]-left[k])]+=1
            for dt in (-1,0,1):
                changes.append(dict(base=a,arm=b,measure=k,choice_change=dt,
                    lost=counts[dt,-1],same=counts[dt,0],gained=counts[dt,1]))
    table("box.csv",scores)
    table("images.csv",images)
    table("permutations.csv",perms)
    table("flips.csv",changes)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=parents(),model="7B",aligned=len(data)*len(ARMS),tests=True,
        fenced=sum(r["fenced"] for r in images),clipped=sum(r["stop"]=="cap" for r in images),
        all_permutations=24**4,derangements=9**4))


if __name__=="__main__":
    main()
