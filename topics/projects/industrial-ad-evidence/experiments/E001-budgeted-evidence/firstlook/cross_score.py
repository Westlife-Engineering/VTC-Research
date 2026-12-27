"""OD03. Within the receiver, do target KVs vary with the writer's instruction?"""
from itertools import product

import numpy as np

from common import expired,parent_file,read_jsonl,save,sha
from firstlook.cross import STATES,MODES
from firstlook.read import scenario
from firstlook.score import measures,target
from fruitqa import design as fruit
from scorecard import dump_metrics,metric,parents,read,table
from slotqa import measure as bottle
from slotqa.design import panel


def get(ids):
    frozen = ids[0]
    h = read(ids[1])
    dom = h["domain"]
    fruit_ = dom=="fruit"
    jobs = fruit.images(frozen) if fruit_ else panel(frozen)
    lab = frozen if fruit_ else ids[3]
    name = "targets" if fruit_ else "labels"
    src = parent_file(lab,name+".jsonl")
    assert sha(src.read_bytes())==read(lab)[name]
    refs = read_jsonl(src)
    qs,words = scenario(dom)
    assert len(jobs)==len(refs)==(19 if fruit_ else 60)
    shards = ("all",) if fruit_ else ("0","1")
    pure,records = {},{}
    for j,shard in enumerate(shards):
        rid = ids[j+1]
        s = read(rid)
        assert s["shard"]==shard and s["inputs"][0]==frozen
        assert all(s[k]==h[k] for k in ("domain","model","prefixes","header","locations","cap","tokens"))
        assert len(h["prefixes"])==2 and len(h["locations"])==2
        assert s["calls"]==12+4*s["n"]
        a,b = [read_jsonl(parent_file(r,"questions.jsonl")) for r in s["ids"]]
        for i,(z,u,v) in enumerate(zip(read_jsonl(parent_file(rid,"cross.jsonl")),a,b,strict=True)):
            expired()
            t = len(shards)*i+j
            ref = refs[t]
            assert z["ticket"]==jobs[t]["ticket"]==ref["ticket"]==u["ticket"]==v["ticket"]
            assert z["image"]==jobs[t]["sha256"]==u["sha256"]==v["sha256"]
            answer = fruit.targets(*ref["qty"]) if fruit_ else bottle.gold(ref["slots"])
            values = {}
            for order,q in enumerate(z["orders"]):
                for receiver,sender,visibility in product(MODES,MODES,STATES):
                    p = q[receiver][sender+"."+visibility]
                    key = order,receiver,sender,visibility
                    if sender==receiver:
                        arm = "blind" if visibility=="blind" else "target"
                        assert p==(u if not order else v)["answers"][receiver][arm]
                    if visibility=="blind":
                        assert pure.setdefault(key,p)==p
                    values[key] = dict(zip(qs,p,strict=True))
            assert len(values)==16
            records[t] = answer,values
    assert len(records)==len(jobs)
    return h,[records[i] for i in range(len(jobs))]


def report(h,rows):
    dom,m = h["domain"],h["model"]
    qs,words = scenario(dom)
    fruit_ = dom=="fruit"
    groups = (dict(all=list(qs),primary=["nectarines","tangerines"],decisions=fruit.DECISIONS) if fruit_
               else dict(all=list(qs),primary=["count"],slots=["upper","lower"],orders=["action","reverse"]))
    groups.update({k:[k] for k in qs if k!="count"})
    tasks,contrasts = [],[]
    for tag,keys in groups.items():
        expired()
        summary = {}
        for idx in rows[0][1]:
            order,receiver,sender,visible = idx
            total = []
            preds = []
            correct = []
            for key in keys:
                y = [t[key] for t,g in rows]
                outputs = [v[idx][key] for gt,v in rows]
                p = [fruit.parse(key,r["raw"]) if fruit_ else bottle.parse(key,r) for r in outputs]
                p = ["" if z=="?" else z for z in p]
                z = np.array([r["scores"] for r in outputs])
                assert z.shape==(len(rows),len(words)) and np.isfinite(z).all()
                tok = [words.index(target(key,s,dom)) for s in y]
                result = measures(p,z,y,tok)
                total.append(result)
                preds.append(p)
                correct.append(np.array(y)==np.array(p))
            acc = np.array(correct)
            def avg(q):
                return np.mean([r[q] for r in total])
            item = dict(domain=dom,model=m,task=tag,order=order,reader=receiver,writer=sender,visibility=visible,
                        n=acc.size,images=len(rows),hit=int(acc.sum()),whole=int(acc.all(0).sum()),
                        rank=avg("rank"),shift=avg("shift"),excess=sum(r["excess"] for r in total),
                        valid=sum(r["valid"] for r in total))
            tasks.append(item)
            summary[idx] = (item,acc,np.array(preds))
        for order in (0,1):
            for role in ("writer","reader","visual"):
                for held in MODES:
                    if role=="writer":
                        positive = (order,held,"attend","evict")
                        negative = (order,held,"ignore","evict")
                    elif role=="reader":
                        positive = (order,"attend",held,"evict")
                        negative = (order,"ignore",held,"evict")
                    else:
                        positive = (order,held,held,"evict")
                        negative = (order,held,held,"blind")
                    a,u,p = summary[positive]
                    b,v,q = summary[negative]
                    def baseline(idx,k):
                        return summary[(*idx[:3],"blind")][0][k]
                    delta = (a["hit"]-baseline(positive,"hit"))-(b["hit"]-baseline(negative,"hit"))
                    contrasts.append(dict(domain=dom,model=m,task=tag,order=order,vary=role,held=held,n=u.size,
                         gain=int((u&~v).sum()),loss=int((v&~u).sum()),change=int((p!=q).sum()),net=a["hit"]-b["hit"],
                         net_minus_blind=delta,shift=a["shift"]-b["shift"],excess=a["excess"]-b["excess"]))
    return tasks,contrasts


def main():
    ids = parents()
    h,rows = get(ids)
    scores,contrasts = report(h,rows)
    table("matrix.csv",scores)
    table("effects.csv",contrasts)
    dump_metrics([metric("cue writer "+h["model"]+" "+h["domain"],"mmad",str(v["order"])+"."+v["held"],
               "primary gap change",v["shift"],"logit","effects.csv")
               for v in contrasts if v["task"]=="primary" and v["vary"]=="writer"])
    save("summary.json",dict(inputs=ids,n=len(rows),domain=h["domain"],model=h["model"],
                             prefix=h["prefixes"],locations=h["locations"]))


if __name__=="__main__":
    main()
