"""NK01. Score transcriptions literally, and require simultaneous validity of complementary checks."""
from itertools import product
import re
import sys

import numpy as np

from batchcode.design import SEED,PAIRS,SIZES,SIDES,restore
from batchcode.read import ARMS,WORDS,spans
from common import expired,read_jsonl,parent_file,save
from scorecard import dump_metrics,metric,parents,read,table

VERIFY = ("left0","left1","right0","right1")
REL = ("equal","different")
ORDER = ("match","mixed")
YN = VERIFY+REL+ORDER
KEYS = SIDES+("both",)+YN


def interpret(key,text):
    v = text.strip()
    if key in SIDES:
        return v if re.fullmatch(r"[0-9]{3}",v) else ""
    if key=="both":
        return " ".join(v.split()) if re.fullmatch(r"[0-9]{3}\s+[0-9]{3}",v) else ""
    assert key in YN
    return v.removesuffix(".").capitalize() if re.fullmatch(r"(?:yes|no)\.?",v,re.I) else ""


def result(d,e,a):
    assert list(e["goals"])==list(KEYS)
    assert tuple(q["key"] for q in d["questions"])==KEYS
    truth = e["goals"]
    out = {k:interpret(k,r["raw"]) for k,r in zip(KEYS,a,strict=True)}
    correct = {k:int(truth[k]==out[k]) for k in KEYS}
    gap = {k:(r["scores"][0]-r["scores"][1])*(1 if truth[k]=="Yes" else -1)
           for k,r in zip(KEYS,a,strict=True) if k in YN}
    done = lambda keys:int(all(correct[k] for k in keys))
    both = done(SIDES)
    readable = int(all(out[s] for s in SIDES))
    same = int(out["left"]==out["right"])
    agree = {k:int(readable and out[k]==("Yes" if (k in ("equal","match"))==same else "No")) for k in REL+ORDER}
    consistent = int(readable and bool(out["both"]) and out["both"]==out["left"]+" "+out["right"])
    pair = e["selection"]
    # A clean truth table includes AA, AB, BA, BB. Equality is independent of either one field.
    exact_yn = sum(t["raw"].strip().lower() in ("yes","no") for t in a[3:])
    data = dict(correct=correct,parsed={k:int(bool(v)) for k,v in out.items()},gap=gap,
                exact_yn=exact_yn,period=sum(bool(out[k]) for k in YN)-exact_yn,
                trans=both,trans_valid=readable,combined=correct["both"],agree=consistent,
                leftverify=done(VERIFY[:2]),rightverify=done(VERIFY[2:]),
                verify=done(VERIFY),rel=done(REL),orders=done(ORDER),inspect=done(REL+ORDER),
                relate_read=int(all(agree[k] for k in REL)),order_read=int(all(agree[k] for k in ORDER)),
                same=int(pair[0]==pair[1]),read_same=int(readable and same),
                swapped=int(pair[0]!=pair[1] and out["left"]==truth["right"] and out["right"]==truth["left"]),
                invalid=sum(not v for v in out.values()),cap=sum(r["stop"]=="cap" for r in a),all=done(KEYS))
    for key in ("rel","orders","inspect","verify","combined"):
        data[key+"_with"]=both*data[key]
        data[key+"_miss"]=(1-both)*data[key]
        data[key+"_lost"]=both*(1-data[key])
    return data


def join(run):
    h = read(run)
    assert h["seed"]==SEED and h["words"]==list(WORDS) and h["cap"]==12
    assert h["arms"]==list(ARMS) and h["calls"]==h["n"]*8*len(ARMS)
    inputs = restore(h["inputs"][0])
    raw = iter(read_jsonl(parent_file(run,"runs.jsonl")))
    results = []
    for r,d in inputs:
        expired()
        templates = set()
        for e in d["entries"]:
            u = next(raw)
            assert u["id"]==d["id"] and all(u[k]==e[k] for k in ("image","selection","size"))
            templates.add(tuple(u["template"]))
            arms = u["arms"]
            assert arms["full"]["content"]==u["visual"]
            for k in ARMS:
                ix = arms[k]["selected"]
                if k in ARMS[2:]:
                    assert ix==[g[0] for g,b in spans(d["xy"],k)]
                assert len(ix)==len(set(ix))==(196 if k=="full" else 49)
                assert all(len(a["scores"])==len(WORDS) for a in arms[k]["answers"])
            assert arms["both"]["selected"]==arms["repeat"]["selected"]
            out = {k:result(d,e,arms[k]["answers"]) for k in ARMS}
            results.append((d,e,out))
        assert len(templates)==1
    assert next(raw,None) is None
    return results,h["model"]


def calc(data,model):
    outcomes,questions,tables,moves,metrics = [],[],[],[],[]
    for size in SIZES:
        group = [(d,y,v) for d,y,v in data if y["size"]==size]
        n = len(group)
        assert n%4==0
        expired()
        for arm in ARMS:
            meta = dict(model=model,size=size,arm=arm)
            z = [v[arm] for d,y,v in group]
            scalar = [k for k,t in z[0].items() if isinstance(t,int)]
            outcome = {k:sum(a[k] for a in z) for k in scalar}
            outcomes.append(dict(**meta,n=n,**outcome))
            for k in ("trans","rel","orders","all"):
                metrics.append(metric("code."+str(size),"trainfit",model+"."+arm,k,outcome[k],"count","success.csv"))
            units = [z[i:i+4] for i in range(0,n,4)]
            for i in range(0,n,4):
                assert tuple(tuple(y["selection"]) for d,y,v in group[i:i+4])==PAIRS
            for k in KEYS:
                ok = [a["correct"][k] for a in z]
                cred = dict(hit=sum(ok),valid=sum(a["parsed"][k] for a in z),
                            quartet=sum(all(a["correct"][k] for a in sub) for sub in units))
                if k in YN:
                    gap = np.array([a["gap"][k] for a in z]).reshape(-1,4)
                    cred.update(delta=gap.mean(),direction=(gap.mean(1)>0).sum(),ties=(gap==0).sum())
                questions.append(dict(**meta,task=k,n=n,**cred))
            stats = {}
            for k in ("trans","combined","rel","orders","inspect","all"):
                stats[k] = sum(all(a[k] for a in sub) for sub in units)
                stats[k+"_same"] = sum(a[k] for a in z if a["same"])
                stats[k+"_different"] = sum(a[k] for a in z if not a["same"])
            tables.append(dict(**meta,base=n//4,**stats))
            for before in ("full","mean","repeat"):
                if before==arm:
                    continue
                for k in ("trans","combined","verify","rel","orders","inspect","all"):
                    diff = np.array([v[arm][k]-v[before][k] for d,y,v in group])
                    moves.append(dict(**meta,baseline=before,task=k,n=n,gain=(diff>0).sum(),loss=(diff<0).sum(),
                                      delta=diff.sum(),positive_bases=(diff.reshape(-1,4).sum(1)>0).sum()))
    return outcomes,questions,tables,moves,metrics


def main():
    trial = parents()[0]
    data,model = join(trial)
    a,b,c,d,m = calc(data,model)
    table("success.csv",a)
    table("questions.csv",b)
    table("truth.csv",c)
    table("moves.csv",d)
    dump_metrics(m)
    save("summary.json",dict(inputs=parents(),model=model,units=len(data)//8,n=len(data),answers=len(data)*11,
                             binary="entire response Yes/No, ignore case, optional single terminal period"))


if __name__=="__main__":
    main()
