"""OO02. A partial certificate can settle inequality, even when a full transcription needs another photo."""
import re
from itertools import product

import numpy as np
from batchcode.design import SIDES
from common import expired,save,parent_file,read_jsonl
from retake.panel import load
from retake.score import parse,STRATA,belongs
from retake.partial import ARMS,WORDS,CAP,questions
from scorecard import dump_metrics,metric,parents,read,table


MODES = ("direct","joint","single","slot","known_slot","blind_copy","abstain")


def censored(s,k):
    if not s or k<0 or k>3:
        return ""
    return s if k==0 else s[:k-1]+"?"+s[k:]


def certificate(record):
    x,y = record
    if not x or not y:
        return ""
    if any(a!=b and "?" not in (a,b) for a,b in zip(x,y,strict=True)):
        return "Different"
    return "R" if "?" in x+y else "Same"


def decoded(k,z,period=False):
    if z["stop"]!="eos":
        return ""
    t = z["raw"].strip()
    if period:
        t = t.removesuffix(".")
    if k.startswith("missing_"):
        return t if re.fullmatch(r"[0-3]",t) else ""
    pattern = r"[0-9?]{3}"
    if k=="joint":
        pattern += " "+pattern
    return t if re.fullmatch(pattern,t) else ""


def truth(g):
    cover = g["mode"] in ("key","other")
    idx = [g["digit"]+1 if cover and g["side"]==i else 0 for i in range(2)]
    gold = [censored(s,k) for s,k in zip(g["codes"],idx,strict=True)]
    assert certificate(gold)==g["target"]["compare"]
    return idx,gold


def methods(g,old,new,period=False):
    idx,gold = truth(g)
    prior = {k:parse(k,v,True) for k,v in old.items()}
    now = {k:decoded(k,v,period) for k,v in new.items()}
    forced = [prior["force_"+k] for k in SIDES]
    hidden = [int(now["missing_"+k] or "-1") for k in SIDES]
    joint = now["joint"].split(" ") if now["joint"] else ["",""]
    combined = dict(joint=joint,single=[now[k] for k in SIDES],
        slot=[censored(s,k) for s,k in zip(forced,hidden,strict=True)],
        known_slot=[censored(s,k) for s,k in zip(forced,idx,strict=True)],blind_copy=forced,
        abstain=["???" if prior[t]=="R" else prior[t] for t in SIDES])
    outputs = {}
    for method in MODES:
        v = combined[method] if method!="direct" else combined["abstain"]
        comp = prior["compare"] if method=="direct" else certificate(v)
        out = {}
        for name,actual in zip(SIDES,v,strict=True):
            out[name] = "R" if "?" in actual else actual
        out["compare"] = comp
        good = {k:t==g["target"][k] for k,t in out.items()}
        flat = "".join(u or "***" for u in v)
        target = "".join(gold)
        hits = [(x,y) for x,y in zip(flat,target,strict=True)]
        avail = [(x,y) for x,y in hits if y!="?"]
        unavail = [(x,y) for x,y in hits if y=="?"]
        outputs[method] = dict(
            joint=int(all(good.values())),both=good["left"] and good["right"],compare=good["compare"],
            request=comp=="R",necessary=g["target"]["compare"]=="R",answered=comp in ("Same","Different"),
            unsupported=g["target"]["compare"]=="R" and comp in ("Same","Different"),
            over=g["target"]["compare"]!="R" and comp=="R",invalid=comp=="",match=comp=="Same",differ=comp=="Different",
            exact=v==gold,valid=all(bool(s) for s in v),readable=len(avail),
            known_ok=sum(a==b for a,b in avail),known_question=sum(a=="?" for a,b in avail),
            hidden=len(unavail),masked=sum(a=="?" for a,b in unavail),invented=sum(a.isdigit() for a,b in unavail),
            pattern=all(a!="*" and (a=="?")== (b=="?") for a,b in hits),asked_for_copy=sum("?" in a for a in v))
    aux = dict(occluded=sum(i>0 for i in idx),slot_ok=sum(i==j for i,j in zip(idx,hidden)),
               slot_both=idx==hidden,positive=sum(i==j and i>0 for i,j in zip(idx,hidden)),
               false_alarm=sum(j>0 and i==0 for i,j in zip(idx,hidden)),
               invalid=sum(j<0 for j in hidden))
    return outputs,aux


def observed(ids):
    uid,prior,rid = ids[:3]
    h,b = read(rid),read(prior)
    assert h["prior"]==prior and h["inputs"][0]==uid==b["inputs"][0] and h["model"]==b["model"]
    assert h["calls"]==432 and h["n"]==144 and len(h["checks"])==18 and h["arms"]==list(ARMS)
    assert h["words"]==list(WORDS) and h["questions"]==questions() and h["cap"]==CAP
    data = load(uid)
    before = read_jsonl(parent_file(prior,"out.jsonl"))
    after = read_jsonl(parent_file(rid,"partial.jsonl"))
    seen,work = {},[]
    assert [x["digest"] for x in after]==list(dict.fromkeys(g["digest"] for g in data))
    for a,z in zip(before,after,strict=True):
        expired()
        assert all(z[k]==a[k] for k in ("digest","pixel","native"))
        assert tuple(z["arms"])==ARMS
        seen[z["digest"]] = {}
        for arm in ARMS:
            x,y = a["arms"][arm],z["arms"][arm]
            assert x["content"]==y["content"] and tuple(y["answers"])==tuple(questions())
            assert all(0<len(t["tokens"])<=CAP and len(t["scores"])==len(WORDS) for t in y["answers"].values())
            seen[z["digest"]][arm] = (x["answers"],y["answers"])
    for arm,k in product(ARMS,questions()):
        a = [v[arm][1][k] for v in seen.values()]
        work.append(dict(model=h["model"],arm=arm,task=k,n=len(a),caps=sum(x["stop"]!="eos" for x in a),
                 valid=sum(bool(decoded(k,x)) for x in a),period=sum(bool(decoded(k,x,True)) for x in a),
                 tokens=sum(len(x["tokens"]) for x in a)))
    return h["model"],[(g,seen[g["digest"]]) for g in data],work,dict(checks=len(h["checks"]),
              top=sum(z["top_match"] for z in h["checks"]),maxdiff=max(z["diff"] for z in h["checks"]))


def totals(seq):
    return {k:sum(x[k] for x in seq) for k in seq[0]}


def evaluate(m,data):
    cert,changes,slot,sensitivity = [],[],[],[]
    for axis in ("edits","unique"):
        rows = data if axis=="edits" else list({g["digest"]:(g,z) for g,z in data}.values())
        strict = [(g,{a:methods(g,*v) for a,v in u.items()}) for g,u in rows]
        loose = [(g,{a:methods(g,*v,True) for a,v in u.items()}) for g,u in rows]
        for cond in STRATA:
            expired()
            r = [u for g,u in strict if belongs(g,cond)]
            n = len(r)
            for a in ARMS:
                meta = dict(model=m,arm=a,counting=axis,condition=cond,n=n)
                slot.append(dict(**meta,**totals([u[a][1] for u in r])))
                for mode in MODES:
                    summary = [u[a][0][mode] for u in r]
                    cert.append(dict(**meta,method=mode,**totals(summary)))
                    if cond=="all":
                        relaxed = [u[a][0][mode] for g,u in loose]
                        sensitivity.append(dict(**meta,method=mode,**totals(relaxed)))
                    if axis=="edits" and cond in ("all","visible_difference","key","ambiguous_other"):
                        for b,w in ((a,"direct"),("full",mode)):
                            if w==mode and a==b:
                                continue
                            delta = {}
                            for k in ("joint","compare","exact"):
                                old = np.array([u[b][0][w][k] for u in r],dtype=bool)
                                new = np.array([z[k] for z in summary],dtype=bool)
                                delta.update({k+"_gain":(new&~old).sum(),k+"_loss":(old&~new).sum()})
                            changes.append(dict(**meta,method=mode,vs=b+"."+w,**delta))
    return cert,changes,slot,sensitivity


def main():
    ids = parents()
    m,data,work,audit = observed(ids)
    scores = evaluate(m,data)
    for name,z in zip(("readback","moves","slots","relax","work"),(*scores,work),strict=True):
        table(name+".csv",z)
    dump_metrics([metric("partial "+m,"trainfit",z["arm"]+"."+z["method"],"supported actions",z["joint"],"count","readback.csv")
             for z in scores[0] if z["counting"]=="edits" and z["condition"]=="all"])
    save("summary.json",dict(inputs=ids,model=m,n=len(data),**audit))


if __name__=="__main__":
    main()
