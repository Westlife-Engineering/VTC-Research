"""OU02. Validate the demonstrations, identity-preserving changes and contextual batch shifts."""
import sys
from itertools import product

import numpy as np

from batchrule.design import CAP,COLORS,FACTORS
from batchrule.measure import TRANSITIONS,answer,linked,record,score,stratum
from batchrule.schedule import JOBS,jobs,units
from common import expired,save,parent_file,read_jsonl
from scorecard import dump_metrics,metric,parents,read,table


def merge(uid,runs):
    checks,received,readouts,unique,design = [],{},{},{},set()
    total = 0
    for rid in runs:
        h = read(rid)
        mode,phase = h["mode"],h["phase"]
        assert h["inputs"][0]==uid and h["arms"]==list(JOBS[mode]) and h["cap"]==CAP
        assert h["batch"]==2 and h["choices"]==[32,33]
        assert set(h["checks"])==set(JOBS[mode])
        design.add((mode,phase,h["model"]))
        for arm,v in h["checks"].items():
            assert bool(v.get("native"))==arm.endswith(".full")
            checks.append(dict(arm=arm,part=h["part"],first_match=int(v["top"]),max_error=v["err"],
                               full_match=int(v["path_same"]) if "path_same" in v else ""))
        for x,z in read(rid,"receipts.json").items():
            assert z==received.setdefault(x,z)
        rows = read_jsonl(parent_file(rid,"out.jsonl"))
        assert len(rows)==h["n"] and sum(r["calls"] for r in rows)==h["answers"]
        for row in rows:
            assert row["key"] not in readouts
            readouts[row["key"]] = row
            total += row["calls"]
    (mode,phase,model), = design
    items,y,demos = units(uid,mode,phase)
    assert len(readouts)==len(items)
    cases = []
    receipts = set()
    for x in items:
        expired()
        k = x["key"]
        z = readouts[k]
        plan,index = jobs(x,demos,mode)
        assert z["calls"]==len(plan) and list(plan)==list(z["answers"])
        for key,(a,s,g) in plan.items():
            t = z["answers"][key]
            for place,(role,v,n) in enumerate(g):
                receipts.add(v["ticket"])
                r = received[v["ticket"]]
                zkey = f"{len(g)}.{place}"
                if zkey not in r["by_count"]:
                    assert mode=="ctrl" and phase=="pilot"
                    zkey = str(len(g))
                assert r["file"]==v["sha256"] and set(r["by_count"][zkey])=={"full","mean"}
            assert t["widths"]==[n for _,_,n in g]
            answer(t["answer"])
            unique.setdefault(a,[]).append((t["words"],sum(t["widths"]),len(t["answer"]["tokens"])))
        obs = {}
        for a in JOBS[mode]:
            obs[a] = {f:z["answers"][j]["answer"] for f,j in index[a].items()}
            base = a.split(".")[0]+".full"
            for f in FACTORS:
                u = z["answers"][index[a][f]]
                v = z["answers"][index[base][f]]
                assert all(u[name]==v[name] for name in ("template","nonvisual","words"))
                if a.startswith(("triad.","pivot.")):
                    g = (1-f[0],*f[1:])
                    w = z["answers"][index[a][g]]
                    assert index[a][g]!=index[a][f] and u["pos"]==w["pos"] and u["template"]==w["template"]
                if a.startswith("triad."):
                    g = (1-f[0],f[1],1-f[2],f[3])
                    assert u["pos"]==z["answers"][index[a][g]]["pos"]
        cases.append(dict(q=y[k],demo=x["demo"],key=k,obs=obs))
    assert receipts==set(received)
    costs = []
    for arm,t in unique.items():
        words,vis,out = np.array(t).T
        slots, = set(vis)
        costs.append(dict(arm=arm,requests=len(vis),images=slots,words_min=words.min(),words_max=words.max(),
                     prefill=(vis+words).mean(),generated=out.sum()))
    return cases,costs,checks,dict(mode=mode,phase=phase,model=model,units=len(items),invocations=total,photos=len(received))


def transitions(cases):
    moves = []
    arms = list(cases[0]["obs"])
    for name in ("rule","change","fixed"):
        items = [z for z in cases if stratum(z["q"])==name]
        if not items:
            continue
        for a,b in product(arms,repeat=2):
            if a==b or (not b.endswith((".full",".mean",".pivot")) and not a.endswith(".query")):
                continue
            part = {}
            for m in (a,b):
                records = [record(x["q"],x["obs"][m]) for x in items]
                part[m] = dict(question=np.array([r[f]["hit"] for r in records for f in FACTORS],bool),
                               all_sites_codes=np.array([all(r[s,j,t,o]["hit"] for s,j in product(range(2),repeat=2))
                                    for r in records for t,o in product(range(2),repeat=2)],bool))
                for typ,d in TRANSITIONS.items():
                    part[m][typ] = np.array([k["both"] for r in records for k in linked(r,d)],bool)
            for k,x in part[a].items():
                y = part[b][k]
                moves.append(dict(group=name,arm=a,vs=b,field=k,n=len(x),gain=(x&~y).sum(),
                             loss=(~x&y).sum(),shared=(x&y).sum()))
    return moves


def main():
    ids = parents()
    cases,cost,checks,meta = merge(ids[0],ids[1:1+int(sys.argv[1])])
    a,b,c = score(cases)
    parts = []
    for color in COLORS:
        _,sub,_ = score([v for v in cases if v["demo"]==color])
        parts.extend(dict(demo=color,**u) for u in sub if u["intervention"] in ("change_photo","change_label"))
    for label,out in (("answers",a),("interventions",b),("factors",c),("demos",parts),("moves",transitions(cases)),
                          ("cost",cost),("audit",checks)):
        table(label+".csv",out)
    dump_metrics([metric("multimodal rule "+meta["model"],"mmad",r["arm"]+"."+r["group"],
            "switched both correct",r["both"],"count","interventions.csv") for r in b if r["intervention"]=="change_photo"])
    save("summary.json",dict(inputs=ids,**meta))


if __name__=="__main__":
    main()
