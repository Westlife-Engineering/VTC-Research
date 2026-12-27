"""NK02. Separate rule accuracy, erroneous text, and contradictory visible evidence."""
import sys
import numpy as np

from batchcode.design import restore,SIZES
from batchcode.score import YN,VERIFY,REL,ORDER,interpret
from batchcode.recheck import header,notes,METHODS
from common import expired,parent_file,read_jsonl,save
from scorecard import metric,dump_metrics,table,read,parents

TASKS = dict(left=VERIFY[:2],right=VERIFY[2:],addresses=VERIFY,pair=REL,rules=ORDER,all=YN)
ANCHORS = ("full","mean","both","repeat")


def outcome(keys,ans,gold):
    assert len(keys)==len(ans)
    out = {}
    for k,u in zip(keys,ans,strict=True):
        v = interpret(k,u["raw"])
        a,b = u["scores"][:2]
        out[k] = dict(hit=int(v==gold[k]),valid=int(bool(v)),yes=int(v=="Yes"),
                      gap=(a-b)*(1 if gold[k]=="Yes" else -1),
                      cap=int(u["stop"]=="cap"),resp=v)
    return out


def join(trial):
    h = read(trial)
    old = h["inputs"][0]
    prev = read(old)
    assert prev["model"]==h["model"] and h["methods"]==list(METHODS)
    assert h["calls"]==h["n"]*8*len(METHODS)+2 and prev["tokens"]==h["tokens"]
    changes = iter(read_jsonl(parent_file(trial,"recheck.jsonl")))
    original = iter(read_jsonl(parent_file(old,"runs.jsonl")))
    rows = []
    for r,d in restore(prev["inputs"][0]):
        expired()
        for entry in d["entries"]:
            raw,x = next(original),next(changes)
            assert x["image"]==raw["image"]==entry["image"]
            text = notes(d,entry,raw)
            same = text["record"]==text["gold"]
            D = {}
            for k in ANCHORS:
                D[k] = outcome(YN,raw["arms"][k]["answers"][3:],entry["goals"])
            for k in METHODS:
                q = x["arms"][k]
                mode,source = k.split(".")
                assert q["header"]==header(text[source],mode=="test")
                assert tuple(q["keys"])==(ORDER if mode=="test" else YN)
                assert q["slots"]==(49 if mode=="visual" else 0)
                D[k] = outcome(q["keys"],q["answers"],entry["goals"])
                if source=="gold" and same:
                    assert x["arms"][mode+".record"]==q
            for mode in ("visual","text"):
                assert x["arms"][mode+".gold"]["text"]==x["arms"][mode+".flip"]["text"]
            rows.append((entry["size"],same,text["gold"].split()[0]==text["gold"].split()[1],D))
    assert next(original,None) is None and next(changes,None) is None
    return rows,h["model"]


def main():
    run = parents()[0]
    rows,model = join(run)
    results,variants,answers,mets = [],[],[],[]
    for size in SIZES:
        group = [(same,eq,d) for sz,same,eq,d in rows if sz==size]
        assert len(group)%4==0
        for method in ANCHORS+METHODS:
            meta = dict(model=model,size=size,mode=method,n=len(group))
            for k,keys in TASKS.items():
                if not all(u in group[0][2][method] for u in keys):
                    continue
                good = lambda d,m=method:all(d[m][u]["hit"] for u in keys)
                z = np.array([good(d) for t,e,d in group])
                prior = np.array([good(d,"mean") for t,e,d in group])
                vs = [d[method][u] for t,e,d in group for u in keys]
                results.append(dict(**meta,task=k,joint=z.sum(),correct=sum(v["hit"] for v in vs),
                                   total=len(vs),valid=sum(v["valid"] for v in vs),caps=sum(v["cap"] for v in vs),
                                   quartet=z.reshape(-1,4).all(1).sum(),gain=(z&~prior).sum(),loss=(prior&~z).sum(),
                                   read=sum(t for t,e,d in group),read_joint=sum(t and good(d) for t,e,d in group),
                                   same=sum(e and good(d) for t,e,d in group),different=sum(not e and good(d) for t,e,d in group),
                                   gap=np.mean([v["gap"] for v in vs])))
                if k in ("addresses","pair","rules"):
                    mets.append(metric("code.rules."+str(size),"trainfit",method,k,z.sum(),"count","recheck.csv"))
            for key in group[0][2][method]:
                t = [d[method][key] for ok,eq,d in group]
                answers.append(dict(**meta,question=key,yes=sum(v["yes"] for v in t),valid=sum(v["valid"] for v in t),
                                    correct=sum(v["hit"] for v in t),gap=np.mean([v["gap"] for v in t])))
        for mode in ("visual","text","test"):
            for task,keys in TASKS.items():
                if mode=="test" and task!="rules":
                    continue
                vals = [(d[mode+".gold"][u],d[mode+".flip"][u]) for t,e,d in group for u in keys]
                variants.append(dict(model=model,size=size,mode=mode,task=task,n=len(vals),
                                     changes=sum(a["resp"]!=b["resp"] for a,b in vals),
                                     corrected=sum(a["hit"] and not b["hit"] for a,b in vals),
                                     broken=sum(b["hit"] and not a["hit"] for a,b in vals),
                                     aligned=np.mean([a["gap"]-b["gap"] for a,b in vals])))
    table("recheck.csv",results)
    table("answers.csv",answers)
    table("flips.csv",variants)
    dump_metrics(mets)
    save("summary.json",dict(inputs=parents(),n=len(rows),model=model))


if __name__=="__main__":
    main()
