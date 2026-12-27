"""NO01. Count exact outputs and exchange inventories inside a fixed total without repeating a product as independent evidence."""
from collections import Counter
from functools import lru_cache
from itertools import combinations

import numpy as np

from common import expired,parent_file,read_jsonl,save,sha
from fruitqa.design import ARMS,KEYS,NUMERIC,DECISIONS,RECORD,WORDS,images,qa,parse,targets
from scorecard import parents,read,table,metric,dump_metrics

TASKS = dict(singles=NUMERIC[:2],record=("both",),reverse=("reverse",),ordered=RECORD,
             total=("total",),counts=NUMERIC+RECORD,relation=DECISIONS[:3],work=DECISIONS[3:],
             all=KEYS)
METHODS = ARMS+("blind",)


def collect(panel,rid):
    h = read(rid)
    meta = read(panel)
    assert h["panel"]==h["inputs"][0]==panel and h["keys"]==list(KEYS) and h["prompts"]==qa()
    rows = images(panel)
    locked = parent_file(panel,"targets.jsonl")
    truth = read_jsonl(locked)
    assert sha(locked.read_bytes())==meta["targets"]
    assert h["n"]==len(rows)==len(truth)==19 and h["calls"]==4*len(rows)+1 and h["methods"]==list(ARMS)
    assert h["words"]==list(WORDS) and h["cap"]==10 and len(h["checks"])==12
    blind = read(rid,"blind.json")
    assert blind["selected"]==[]
    data,layout = [],{}
    for z,d,r in zip(read_jsonl(parent_file(rid,"read.jsonl")),truth,rows,strict=True):
        assert z["ticket"]==d["ticket"]==r["ticket"] and z["sha256"]==r["sha256"]
        assert z["arms"]["full"]["content"]==z["meta"]["392"]["native"]
        assert z["arms"]["small"]["content"]==z["meta"]["196"]["native"]
        z["arms"]["blind"] = blind
        answers = {}
        raw = {}
        for k,a in z["arms"].items():
            count = {"full":196,"raster":196,"mean":49,"small":49,"blind":0}[k]
            idx = [i for i in range(196) if i%2==0 and (i//14)%2==0] if k=="mean" else list(range(count))
            assert a["selected"]==idx
            template = "blind" if k=="blind" else "visual"
            assert a["templates"]==layout.setdefault(template,a["templates"])
            assert len(set(a["templates"]))==len(a["answers"])==len(KEYS)
            assert all(len(t["scores"])==len(WORDS) and np.isfinite(t["scores"]).all()
                       and 0<len(t["tokens"])<=h["cap"] for t in a["answers"])
            raw[k] = dict(zip(KEYS,a["answers"],strict=True))
            answers[k] = {q:parse(q,t["raw"]) for q,t in raw[k].items()}
        data.append(dict(ticket=r["ticket"],qty=tuple(d["qty"]),truth=targets(*d["qty"]),answers=answers,raw=raw,
                         repairs=sum(int(bool(v["repair"])) for v in z["meta"].values())))
    return data,h


def passed(d,method,keys):
    a = d["answers"][method]
    return all(a[k]==d["truth"][k] for k in keys)


def measures(data,methods=METHODS,comparisons=(("full","mean"),("mean","raster"),("mean","small"),
                                               ("blind","mean"),("raster","full"))):
    groups = [("all",data)]
    groups += [(str(t),[r for r in data if sum(r["qty"])==t]) for t in range(5)]
    result,questions,moves = [],[],[]
    for label,g in groups:
        assert g
        for method in methods:
            z = [r["answers"][method] for r in g]
            yes = lambda item:int(bool(item))
            pair = lambda a:tuple(map(int,a.split())) if a else None
            # What subsequent questions could be answered mechanically from the one record?
            saved = [targets(*pair(a["both"])) if a["both"] and sum(pair(a["both"]))<10 else {} for a in z]
            counts = {k:sum(passed(r,method,qs) for r in g) for k,qs in TASKS.items()}
            row = dict(group=label,arm=method,n=len(g),**counts)
            row.update(consistent=sum(yes(a["both"] and a["reverse"] and pair(a["both"])==pair(a["reverse"])[::-1]) for a in z),
                       sum_read=sum(yes(a["both"] and sum(pair(a["both"]))==sum(d["qty"])) for a,d in zip(z,g)),
                       sum_agree=sum(yes(a["both"] and str(sum(pair(a["both"])))==a["total"]) for a in z),
                       kinds=len({a["both"] for a in z if a["both"]}),
                       relations_from_record=sum(all(v.get(t)==d["truth"][t] for t in TASKS["relation"]) for v,d in zip(saved,g)),
                       work_from_record=sum(all(v.get(t)==d["truth"][t] for t in TASKS["work"]) for v,d in zip(saved,g)),
                       rel_given=sum(passed(r,method,("both",)+TASKS["relation"]) for r in g),
                       work_given=sum(passed(r,method,("both",)+TASKS["work"]) for r in g),
                       hit=sum(int(r["truth"][k]==a[k]) for r,a in zip(g,z) for k in KEYS),
                       invalid=sum(int(not a[k]) for a in z for k in KEYS),
                       cap=sum(int(d["raw"][method][k]["stop"]=="cap") for d in g for k in KEYS))
            result.append(row)
            if label!="all":
                continue
            for k in KEYS:
                gold = [d["truth"][k] for d in g]
                t = [a[k] for a in z]
                valid = sum(int(bool(o)) for o in t)
                hit = sum(int(a==b) for a,b in zip(gold,t))
                avg = np.mean([np.mean([a==s for a,b in zip(t,gold) if b==s]) for s in sorted(set(gold))])
                questions.append(dict(arm=method,task=k,n=len(g),hit=hit,valid=valid,balanced=avg,
                       types=len(set(gold)),printed=len({o for o in t if o}),majority=max(Counter(gold).values())))
        if label!="all":
            continue
        for base,arm in comparisons:
            for k,keys in TASKS.items():
                left = np.array([passed(d,base,keys) for d in g])
                right = np.array([passed(d,arm,keys) for d in g])
                moves.append(dict(base=base,arm=arm,task=k,n=len(g),gain=int((right&~left).sum()),
                                  loss=int((left&~right).sum()),kept=int((left&right).sum())))
    return result,questions,moves


@lru_cache(None)
def label_orders(values):
    """All distinct assignments of the same multiset to n labeled images."""
    def recur(labels,slots):
        if not labels:
            yield ()
            return
        target = min(labels)
        other = tuple(t for t in labels if t!=target)
        for subset in combinations(slots,len(labels)-len(other)):
            keep = tuple(k for k in slots if k not in subset)
            for sub in recur(other,keep):
                yield tuple(target if k in subset else sub[keep.index(k)] for k in slots)
    return np.array(list(recur(values,tuple(range(len(values))))))


def permutation(scores,labels):
    # scores[i,k] evaluates inventory k on image i using first-token logits.
    n = len(labels)
    orders = label_orders(tuple(int(k) for k in labels))
    assert (orders==labels).all(1).sum()==1
    i,j = np.triu_indices(n,1)
    a,b = orders[:,i],orders[:,j]
    m = a!=b
    counts = m.sum(1)
    assert counts.min()==counts.max()>0
    delta = (scores[i,a]-scores[i,b]+scores[j,b]-scores[j,a])/2
    values = (delta*m).sum(1)/counts
    observed = (orders==labels).all(1)
    trial = delta[observed][m[observed]]
    return values[observed].item(),values,trial


def gap(data,method,which,total):
    records = []
    for r in data:
        a = r["raw"][method]
        quantities = []
        for k in which:
            logits = np.array(a[k]["scores"][:total+1])
            if k in ("tangerines","reverse"):
                logits = logits[::-1]
            quantities.append(logits)
        records.append(np.mean(quantities,axis=0))
    return np.asarray(records)


def matched(data,methods=METHODS,increments=(("full","mean"),("raster","mean"),("small","mean"))):
    stats = []
    for name,which in (("singles",NUMERIC[:2]),("ordered",RECORD)):
        for arm,base in ([(a,None) for a in methods]+list(increments)):
            expired()
            observed = 0.
            perm = np.array([0.])
            total_pairs = 0
            positive = 0
            for t in (2,3):
                g = [r for r in data if sum(r["qty"])==t]
                scores = gap(g,arm,which,t)
                if base:
                    scores -= gap(g,base,which,t)
                labels = np.array([r["qty"][0] for r in g])
                obs,draw,trials = permutation(scores,labels)
                meta = dict(task=name,arm=arm,base=base or "none")
                stats.append(dict(**meta,total=t,n=len(g),pairs=len(trials),positive=int((trials>0).sum()),
                                  contrast=obs,orders=len(draw),tail=float((draw>=obs).mean())))
                observed += obs
                perm = (perm[:,None]+draw[None,:]).flatten()
                total_pairs += len(trials)
                positive += int((trials>0).sum())
            assert len(perm)==10080
            stats.append(dict(**meta,total="both",n=13,pairs=total_pairs,positive=positive,contrast=observed/2,
                              orders=len(perm),tail=float((perm>=observed).mean())))
    return stats


def main():
    ids = parents()
    records,h = collect(*ids[:2])
    results,questions,moves = measures(records)
    table("counts.csv",results)
    table("components.csv",questions)
    table("moves.csv",moves)
    table("matched.csv",matched(records))
    dump_metrics([metric("fruit record "+h["model"],"mmad",r["arm"],"joint transcription",r["record"],
                         "correct","counts.csv") for r in results if r["group"]=="all"])
    save("summary.json",dict(inputs=ids,model=h["model"],n=len(records),checks=h["checks"],
                             repairs=sum(d["repairs"] for d in records),orders=10080))


if __name__=="__main__":
    main()
