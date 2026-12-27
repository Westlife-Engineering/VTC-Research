"""NL03. Paired box-coordinate and quality effects of representation-preserving interventions."""
from collections import Counter
import csv
from pathlib import Path
import runpy

import numpy as np
from transformers import AutoTokenizer

from common import expired,parent_file,read_jsonl,save
from contrast.assets import directory
from multitask.grade import bootstrap
from multitask.release import BOX,load,SOURCES
from pointqa.anchor import BASE,ARMS
from pointqa.box_read import CAP,PROMPT
from pointqa.boxrules import area,center,evaluate,parse_box
from pointqa.drift import centroid
from reallocateqa.plan import pieces
from scorecard import dump_metrics,metric,parents,read,table

F,M,O=BASE
BL,TR,BR,OB,G,R,V=ARMS
ALL=(*BASE,*ARMS)
MEASURES=("hit","gap","iou","overlap","half","valid","x","y","w","h","area","r")
CLOSED=("x","y","w","h","area","r")
STEPS=((M,BL),(M,TR),(M,BR),(O,OB),(M,G),(G,R),(R,V),(M,V))
PAIRS=(*STEPS,*((F,a) for a in ALL if a!=F))


def verify(x,y,replay):
    for k in ("image","id","reference","visual","refvis","values","repair","normal_repair","template","text","design"):
        assert x[k]==y[k]
    items=x["arms"]
    assert tuple(items)==ALL
    for a in BASE:
        w=y["arms"][a]
        assert all(items[a][k]==w[k] for k in ("selected","content"))
        assert ("answer" in items[a])==replay
        if replay:
            assert w["answer"]==items[a]["answer"]
    expected={M:[28*i+2*j for i in range(7) for j in range(7)],F:list(range(196))}
    for a,k in ((BL,14),(TR,1),(BR,15)):
        assert items[a]["content"]==items[M]["content"]
        expected[a]=[j+k for j in expected[M]]
    blocks=pieces(x["design"]["own"],"hot")
    expected[O]=[g[0] for g,w in blocks]
    expected[OB]=[max(g)//14*14+g[0]%14 for g,w in blocks]
    assert items[OB]["content"]==items[O]["content"]
    expected[V]=expected[F]
    expected[G]=[k for j in expected[M] for k in [j]*4]
    expected[R]=[i//28*28+(i%14)//2*2 for i in range(196)]
    assert items[V]["content"]==items[R]["content"]
    for a in ALL:
        assert items[a]["selected"]==expected[a]


def assemble(runs,reference):
    legacy={(r["id"],r["arm"]):r for r in csv.DictReader(parent_file(reference,"images.csv").open())}
    boxes=load("mmad_bbox.json",BOX)
    tokenizer=AutoTokenizer.from_pretrained(directory("7B"),local_files_only=True)
    results=[];checks=[]
    for run in runs:
        h=read(run)
        assert h["n"]==40 and h["model"]=="7B" and h["prompt"]==PROMPT and h["cap"]==CAP
        assert h["calls"]==286 and tuple(h["arms"])==ARMS and h["inputs"][3]==reference
        old=read_jsonl(parent_file(h["inputs"][2],"boxes.jsonl"))
        new=read_jsonl(parent_file(run,"boxes.jsonl"))
        assert len(new)==len(old)==40
        for i,(x,y) in enumerate(zip(new,old,strict=True)):
            expired()
            replay=i in (0,20)
            verify(x,y,replay)
            uid=x["id"]
            b=boxes[uid]
            w,hgt=b["width"],b["height"]
            truth=[(a/w,d/hgt,c/w,e/hgt) for a,d,c,e in b["gt_boxes"]]
            tx,ty,mass=centroid(truth)
            meta=legacy[uid,F]
            assert meta["part"]=="rest" and abs(mass-float(meta["area"]))<1e-12
            info=dict(id=uid,index=int(meta["index"]),source=meta["source"],category=meta["category"],
                      tx=tx,ty=ty,nbox=len(truth),truth_area=mass)
            checks.append(dict(**info,replay=replay,anchor_equal=True))
            record={}
            for arm in ALL:
                z=(y if arm in BASE else x)["arms"][arm]["answer"]
                ids=z["tokens"]
                assert len(ids)<=CAP and (ids[-1] in (151643,151645))==(z["stop"]=="eos")
                assert tokenizer.decode(ids,skip_special_tokens=True)==z["raw"]
                live=tokenizer.decode(ids[:-1] if z["stop"]=="eos" else ids,skip_special_tokens=False)
                status,bb=parse_box(live,z["stop"])
                cx,cy=center(bb) or (None,None)
                q=info.copy()
                q.update(arm=arm,k=len(x["arms"][arm]["selected"]),raw=live,status=status,tokens=len(ids),stop=z["stop"],
                         valid=int(bb is not None),box=str(bb))
                q.update(dict(zip(MEASURES[:5],evaluate(bb,truth),strict=True)))
                q.update(x=(cx-.5)*14 if bb else None,y=(cy-.5)*14 if bb else None,
                    w=(bb[2]-bb[0])*14 if bb else None,h=(bb[3]-bb[1])*14 if bb else None,
                    area=area(bb) if bb else None,r=np.hypot(cx-.5,cy-.5)*14 if bb else None)
                if arm in BASE:
                    prior=legacy[uid,arm]
                    assert q["raw"]==prior["raw"] and q["status"]==prior["status"]
                    assert all(abs(q[k]-float(prior[k]))<1e-12 for k in MEASURES[:6])
                record[arm]=q
            results.append(record)
    assert len(results)==len({r[F]["id"] for r in results})==80
    assert Counter(r[F]["source"] for r in results)=={s:20 for s in SOURCES}
    table("replication.csv",checks)
    table("images.csv",[q for r in results for q in r.values()])
    return results


def compare(rset,source):
    tables=[];effects=[];factors=[]
    def col(a,k):
        return np.asarray([r[a][k] for r in rset],float)
    v={(a,k):col(a,k) for a in ALL for k in MEASURES}
    src=np.array([r[F]["source"] for r in rset])
    cache={}
    def account(label,k,diff,arm,base):
        ids=np.isfinite(diff)
        if not ids.any():
            return {}
        key=ids.tobytes()
        if key not in cache:
            cache[key]=bootstrap(src[ids])
        ix=cache[key]
        f=np.sum if k in ("valid","hit","overlap","half") and label=="pair" else np.mean
        x=diff[ids]
        lo,hi=np.quantile(f(x[ix],1),[.025,.975])
        return dict(group=source,kind=label,arm=arm,base=base,measure=k,n=len(x),delta=f(x),
                    lo=lo,hi=hi,median=np.median(x),positive=(x>1e-10).sum(),
                    negative=(x< -1e-10).sum(),tied=(abs(x)<=1e-10).sum())
    for arm in ALL:
        row=dict(group=source,arm=arm,n=len(rset),cap=sum(t[arm]["stop"]=="cap" for t in rset),
                 fenced=sum(t[arm]["raw"].strip().startswith(chr(96)*3) for t in rset),
                 distinct=len({t[arm]["box"] for t in rset if t[arm]["valid"]}))
        for k in MEASURES:
            row[k]=(np.sum if k in ("valid","hit","overlap","half") else np.nanmean)(v[arm,k])
        tables.append(row)
    for base,arm in PAIRS:
        for k in MEASURES:
            effects.append(account("pair",k,v[arm,k]-v[base,k],arm,base))
    for k in MEASURES:
        a,b,c,d=[v[q,k] for q in (M,BL,TR,BR)]
        for name,t in (("vertical",((b-a)+(d-c))/2),("horizontal",((c-a)+(d-b))/2),
                       ("interaction",(d-c)-(b-a))):
            factors.append(account("corner",k,t,name,"factor"))
        path=[v[q,k] for q in (M,G,R,V,F)]
        allowed=np.isfinite(np.sum(path,axis=0))
        for base,arm in zip((M,G,R,V),(G,R,V,F)):
            factors.append(account("chain",k,np.where(allowed,v[arm,k]-v[base,k],np.nan),arm,base))
    return tables,effects,factors


def main():
    r1,r2,ref=parents()[:3]
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_pointqa.py"))
    for k in ("test_boxes","test_anchors"):
        tests[k]()
    rows=assemble((r1,r2),ref)
    grouped={"rest":rows,"common":[r for r in rows if all(v["valid"] for v in r.values())],
             "single":[r for r in rows if r[F]["nbox"]==1],"small":[r for r in rows if r[F]["truth_area"]<=.01]}
    grouped.update({s:[r for r in rows if r[F]["source"]==s] for s in SOURCES})
    scores=[];effects=[];factors=[];metrics=[]
    for g,d in grouped.items():
        expired()
        s,e,t=compare(d,g)
        scores.extend(s)
        effects.extend(e)
        factors.extend(t)
    for r in scores:
        if r["group"]=="rest":
            for k in ("hit","iou","valid","x","y"):
                metrics.append(metric("mmad.anchor","mmad",r["arm"],k,r[k],
                    "images" if k in ("hit","valid") else "grid" if k in ("x","y") else "normalized","box.csv"))
    agreement=[]
    for left,right in PAIRS:
        pair=[(r[left],r[right]) for r in rows if r[left]["valid"] and r[right]["valid"]]
        agreement.append(dict(base=left,arm=right,n=len(rows),
            same_text=sum(r[left]["raw"]==r[right]["raw"] for r in rows),legal_pair=len(pair),
            same_box=sum(a["box"]==b["box"] for a,b in pair),
            same_center=sum(abs(a["x"]-b["x"])+abs(a["y"]-b["y"])<1e-10 for a,b in pair),
            mean_abs_dx=np.mean([abs(a["x"]-b["x"]) for a,b in pair]),
            mean_abs_dy=np.mean([abs(a["y"]-b["y"]) for a,b in pair]),
            unchanged_hit=sum(r[left]["hit"]==r[right]["hit"] for r in rows)))
    table("agreement.csv",agreement)
    table("box.csv",scores)
    table("effects.csv",effects)
    table("factors.csv",factors)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=parents(),model="7B",n=len(rows),tests=True,seed=2481,bootstrap=4096,
        groups={g:len(d) for g,d in grouped.items()},replay=12,aligned=240,
        status=dict(Counter(r[k]["status"] for r in rows for k in ARMS))))


if __name__=="__main__":
    main()
