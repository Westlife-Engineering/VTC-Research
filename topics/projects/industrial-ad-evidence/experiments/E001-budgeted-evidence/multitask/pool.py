"""MF04. Count per-image conflicts exactly, charging for distinct vectors in the union."""
from collections import Counter
from itertools import combinations
import sys

import numpy as np

from common import expired, save
from multitask.grade import LIVE, ALL
from multitask.prior_score import join, PROBES
from multitask.release import load, AUDIT, SOURCES
from multitask.vqa import ABC
from scorecard import dump_metrics, metric, parents, read, table


def frontier(row,answers):
    # Mean vectors and a sampled vector at a shared coordinate are different data.
    content = {a:{(a=="mean",i) for i in row["arms"][a]["selected"]} for a in LIVE}
    assert all(len(z)==49 for z in content.values())
    options = {a:{i for i,v in enumerate(answers) if v[a]["hit"]} for a in LIVE}
    all_hits = set.union(*options.values())
    candidates = []
    for n in range(1,len(LIVE)+1):
        for sub in combinations(LIVE,n):
            u = set.union(*(options[a] for a in sub))
            size = len(set.union(*(content[a] for a in sub)))
            candidates.append((len(u),size,len(sub)))
    winner = min(candidates,key=lambda z:(-z[0],z[1],z[2]))
    single = max(x for x,k,n in candidates if n==1)
    assert winner[0]==len(all_hits) and (winner[2]==1)==(single==winner[0])
    out = dict(n=len(answers),full=sum(v["full"]["hit"] for v in answers),best_shared=single,
               question_oracle=winner[0],gap=winner[0]-single,union=winner[1],pools=winner[2],
               n_best=sum(len(v)==single for v in options.values()),unreachable=len(answers)-len(all_hits))
    for limit in (49,64,80,98,147,196):
        out["k"+str(limit)] = max(x for x,k,n in candidates if k<=limit)
    return out


def report(pool,model,source,group):
    n = len(pool)
    assert n
    out = dict(model=model,source=source,group=group,images=n,questions=sum(v["n"] for v in pool))
    for key in ("full","best_shared","question_oracle","k49","k64","k80","k98","k147","k196"):
        out[key] = sum(v[key] for v in pool)
        out[key+"_all"] = sum(v[key]==v["n"] for v in pool)
    conflict = [v for v in pool if v["gap"]]
    return dict(**out,conflict=len(conflict),extra=sum(v["gap"] for v in conflict),
                union_mean=np.mean([v["union"] for v in pool]),max_union=max(v["union"] for v in pool),
                changed_mean=np.mean([v["union"] for v in conflict]) if conflict else "",
                unique_best=sum(v["n_best"]==1 for v in pool),never=sum(v["unreachable"] for v in pool))


def main():
    inputs = parents()[:2]
    known = load(".verification/asset_audit.json",AUDIT)["anomaly_detection_label_conflicts_vs_official_path"]
    conflict = {v["id"] for v in known}
    aggregate,orders,formats,metrics,pairing = [],[],[],[],[]
    flags = {}
    ids = []
    canonical = {}
    for rid in inputs:
        expired()
        data,model = join(read(rid)["inputs"])
        ids.append({r["id"] for r,d,q in data})
        fmt = {a:Counter() for a in ("full",*LIVE,*PROBES,"layout")}
        people = []
        bad = []
        for r,d,obs in data:
            for k,(task,by) in zip(r["questions"],obs,strict=True):
                if k["id"] in conflict:
                    bad.append(k["id"])
                assert canonical.setdefault(k["id"],(task,k["prompt"],k["answer"]))==(task,k["prompt"],k["answer"])
                if task.startswith("ad."):
                    assert k["options"][ABC.index(k["answer"])].lower().strip().rstrip(".") in ("yes","no")
                for a,v in by.items():
                    fmt[a].update(valid=v["valid"],first=v["token"],strict=v["strict"],hit=v["hit"],tie=v["tie"],
                                  cap=v["limit"],first_vs_answer=v["token"]!=v["hit"],n=1)
            for group in ("all","full_correct","full_wins_reference","full_wins_text"):
                keep = [v for t,v in obs if (group=="all" or v["full"]["hit"] and
                        (group=="full_correct" or group=="full_wins_reference" and not v["reference"]["hit"]
                         or group=="full_wins_text" and not v["text"]["hit"]))]
                if keep:
                    people.append((r,group,frontier(d,keep)))
            if r["status"]=="abnormal":
                key = r["id"]
                assert len(obs)==5
                p = frontier(d,[v for t,v in obs])
                flags.setdefault(key,{})[model] = (p["gap"],p["best_shared"],p["question_oracle"])
        for a,x in fmt.items():
            formats.append(dict(model=model,arm=a,**x))
        for task in ALL:
            values = [(q,by) for r,d,obs in data for q,(t,by) in zip(r["questions"],obs,strict=True) if t==task]
            for arity in sorted({len(q["options"]) for q,v in values}):
                rows = [(q,v) for q,v in values if len(q["options"])==arity]
                for k in ("gold","full","local","text","reference","wrong"):
                    counts = Counter(q["answer"] if k=="gold" else v[k]["resp"] for q,v in rows)
                    orders.append(dict(model=model,task=task,arm=k,arity=arity,n=len(rows),
                                       **{c:counts[c] for c in ABC},invalid=counts[None],
                                       mode=max(counts.values()),conflict=sum(q["id"] in conflict for q,v in rows)))
        for src in ("all",*SOURCES):
            for kind in ("abnormal","normal"):
                for role in ("all","full_correct","full_wins_reference","full_wins_text"):
                    pool = [p for r,g,p in people if r["status"]==kind and (src=="all" or r["source"]==src) and g==role]
                    if not pool:
                        continue
                    row = report(pool,model,src,kind+"."+role)
                    aggregate.append(row)
                    if src=="all" and role=="all":
                        metrics.append(metric("mmad.oracle."+kind,"mmad",model,"conflicts",row["conflict"],
                                              "images","oracle.csv"))
        print(model,len(data),"conflicts with path",len(bad))
    assert ids[0]==ids[1] and len(flags)==96
    for a in (0,1):
        for b in (0,1):
            sub = [p for p in flags.values() if (p["3B"][0]>0)==a and (p["7B"][0]>0)==b]
            pairing.append(dict(conflict3=a,conflict7=b,n=len(sub),extra3=sum(r["3B"][0] for r in sub),
                                extra7=sum(r["7B"][0] for r in sub)))
    table("oracle.csv",aggregate)
    table("cross.csv",pairing)
    table("formats.csv",formats)
    table("order.csv",orders)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=inputs,panel=len(ids[0]),questions=len(canonical),
                             known_label_conflicts_in_panel=len(conflict&set(canonical)),combinations=15))


if __name__=="__main__":
    main()
