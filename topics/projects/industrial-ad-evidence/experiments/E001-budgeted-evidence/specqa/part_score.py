"""NT02. Matched layout effects on identical-pixel pairs, grouped by original image."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import runpy

import numpy as np
from transformers import AutoTokenizer

from common import expired,parent_file,read_jsonl,save
from contrast.assets import directory
from scorecard import dump_metrics,metric,parents,read,table
from specqa.design import QUESTIONS,targets
from specqa.parts import coverage,LAYOUTS
from specqa.score import evaluate,PAIR,summarize

CONTRASTS=("RC","BF","RB","CF","RA","EF","RF","CB")
KEYS=(*PAIR,"count","self_consistent","same_miss","reversed_error","miss_complete",
      "pass_bias","copy_code","bad_copy","energy","tiles")
DIFF=("all4","copy4","count","direct","invert","pass_bias","miss_complete","same_miss")


def join(run):
    h=read(run)
    panel,_,_,anchor,score=h["inputs"][:5]
    assert read(score)["inputs"]==[anchor]
    assert h["model"]=="7B" and tuple(h["prompts"])==QUESTIONS
    assert tuple(h["layouts"])==LAYOUTS and h["calls"]==24*26*2+1
    assert len(h["checks"])==26 and h["n"]==24
    design={r["id"]:r for r in read_jsonl(parent_file(panel,"design.jsonl"))}
    prior={(r["id"],r["case"][0]):r for r in read_jsonl(parent_file(anchor,"qa.jsonl"))
           if r["case"][0]==r["case"][1]}
    tokenizer=AutoTokenizer.from_pretrained(directory("7B"),local_files_only=True)
    raw=read_jsonl(parent_file(run,"part.jsonl"))
    assert len(raw)==len(prior)==24
    data={};checks=[];audits=[];energies=[]
    for r in raw:
        expired()
        item=r["id"]
        i,j=r["case"]
        d=design[item]
        assert i==j and r["product"]==d["product"] and d["xy"]==r["xy"]
        old=prior[item,i]
        g=coverage(d["xy"])
        assert r["groups"]==g and r["image"]==old["images"][0]==old["images"][1]
        assert all(r["hashes"][k]==r["image"]["hashes"][k]["content"] for k in "FR")
        assert len(set(r["hashes"].values()))==8
        assert len(r["energy"])==49 and min(r["energy"])>0
        assert tuple(r["arms"])==LAYOUTS
        product=d["product"]
        assert (product,i) not in data
        rec=data[product,i]={}
        truth=targets(i,i,d["codes"])
        for k,e in enumerate(r["energy"]):
            energies.append(dict(product=product,i=i,group=k,plate=int(k in g["C"]),away=int(k in g["A"]),
                                 norm2=e,fraction=e/sum(r["energy"])))
        for arm,ans in r["arms"].items():
            assert len(ans)==8
            for y in ans:
                assert tokenizer.decode(y["tokens"],skip_special_tokens=True)==y["raw"]
                assert len(y["tokens"])<=8 and (y["tokens"][-1] in (151643,151645))==(y["stop"]=="eos")
            if arm in ("FF","RF","FR","RR"):
                prev=old["arms"][arm]
                audits.append(dict(product=product,i=i,arm=arm,same=sum(x==y for x,y in zip(ans,prev)),
                    tokens=sum(x["tokens"]==y["tokens"] for x,y in zip(ans,prev)),
                    maxdiff=np.max(abs(np.asarray([x["scores"] for x in ans])-np.asarray([y["scores"] for y in prev])))))
            mask=set(g[arm[0]])^set(g[arm[1]])
            energy=sum(r["energy"][k] for k in sorted(mask))/sum(r["energy"])
            meta=dict(product=product,i=i,arm=arm)
            pair,qs,pred=evaluate(meta,ans,truth,h["tokens"])
            same_miss=int(pair["copy4"] and not pair["direct"])
            pair.update(count=sum(x["correct"] for x in qs),self_consistent=int(pair["copy4"] and pair["all4"]),
                        same_miss=same_miss,reversed_error=int(pair["copy4"] and not pair["invert"]),
                        miss_complete=int(pair["copy4"] and not pair["all4"]),
                        pass_bias=sum(x["margin"] for x in qs)/4,
                        copy_code=sum(pred[k]==truth[k] for k in range(4,8)),
                        bad_copy=sum(not pred[k] for k in range(4,8)),tiles=len(mask),energy=energy)
            assert pair["miss_complete"]==pair["readable_miss"]
            rec[arm]=pair
            for q in qs:
                q["changed"]=(int((q["q"]//2==0)==("L" in arm)) if set(arm)&set("LU") else -1)
                q["error_readable"]=int(q["loaded"] and not q["correct"])
                checks.append(q)
    table("replay.csv",audits)
    table("energy.csv",energies)
    table("checks.csv",checks)
    table("pairs.csv",[v for row in data.values() for v in row.values()])
    return data,checks,audits


def interaction(data,a,b):
    same=[a+a,b+b]
    crossed=[a+b,b+a]
    for k in DIFF:
        values=defaultdict(float)
        x=[];y=[]
        for (p,i),z in data.items():
            m=sum(z[arm][k] for arm in same)/2
            n=sum(z[arm][k] for arm in crossed)/2
            values[p]+=m-n
            x.append(m)
            y.append(n)
        assert len(values)==6
        scale=1/24 if k=="pass_bias" else 1
        gap=sum(x)-sum(y)
        assert abs(sum(values.values())-gap)<1e-9
        yield dict(a=a,b=b,key=k,matched=sum(x)*scale,mismatched=sum(y)*scale,delta=gap*scale,
            low=min(gap-t for t in values.values())/(20 if k=="pass_bias" else 1),
            high=max(gap-t for t in values.values())/(20 if k=="pass_bias" else 1),
            pos=sum(t>0 for t in values.values()),negative=sum(t<0 for t in values.values()),
            exact=sum(all(z[arm]["copy4"] for arm in same+crossed) for z in data.values()),
            focus=sum((sum(z[arm]["all4"] for arm in same)-sum(z[arm]["all4"] for arm in crossed))/2
                for z in data.values() if all(z[arm]["copy4"] for arm in same+crossed)))


def main():
    run=parents()[0]
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_specqa.py"))
    for k,v in tests.items():
        if k.startswith("test_"):
            v()
    data,checks,audits=join(run)
    rows=[q for r in data.values() for q in r.values()]
    s=summarize(rows,KEYS,[(),("product",)])
    table("groups.csv",s)
    c=summarize(checks,("correct","legal","strict","loaded","rank","first","margin","error_readable"),
                [(),("reverse",),("side",),("changed",),("changed","reverse")])
    table("questions.csv",c)
    table("effects.csv",[row for a,b in CONTRASTS for row in interaction(data,a,b)])
    dump_metrics([metric("specqa.parts","trainfit",r["arm"],k,r[k],"pairs","groups.csv")
                  for r in s if r["level"]=="all" for k in ("all4","copy4","direct","same_miss")])
    save("summary.json",dict(inputs=parents(),model="7B",tests=True,n=len(rows),questions=len(checks)*2,
         exact=sum(r["same"] for r in audits),tokens=sum(r["tokens"] for r in audits),
         ref_n=len(audits)*8,err=max(r["maxdiff"] for r in audits),
         outputs=sum(x["check_tokens"]+x["digit_tokens"] for x in rows)))


if __name__=="__main__":
    main()
