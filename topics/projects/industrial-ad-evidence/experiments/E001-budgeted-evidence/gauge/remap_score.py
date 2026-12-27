"""OM02. Center the question on a line without giving it any label. Test the layout also on a fixed object."""
from collections import Counter

import numpy as np

from amend.panel import SETS,queries
from common import expired,parent_file,read_jsonl,save
from gauge.inner import ALL,targets
from gauge.read import LIMIT
from gauge.remap import MID,MODES
from gauge.score import axis,join,side,regime,metrics,ZONES
from scorecard import dump_metrics,metric,parents,read,table


def check(row):
    meta = row["meta"]
    assert [u["line"] for u in meta]==list(ALL)
    assert meta[MID]["source"]==meta[MID]["pixel"]==row["mean"]
    assert len({u["raw"] for u in meta})==len(ALL)
    assert row["kernel_error"]<=.03125 and set(row["arms"])==set(MODES)
    middle = row["arms"]["pool"][MID]
    for arm in row["arms"].values():
        assert len(arm)==len(ALL) and arm[MID]==middle
        assert all(0<len(t["tokens"])<=LIMIT for t in arm)
    return middle


def observations(ids):
    m,data,old_checks = join(ids)
    q = queries(ids[0])
    checks,grid = [],{}
    same,exact = 0,0
    for part,rid in enumerate(ids[4:6]):
        h = read(rid)
        assert h["part"]==str(part) and h["model"]==m and h["inputs"][0]==ids[0] and h["prior"]==ids[2+part]
        assert h["calls"]==156 and h["n"]==36 and len(h["checks"])==12 and h["arms"]==list(MODES)
        assert h["cap"]==LIMIT and h["lines"]==list(ALL)
        checks.extend(h["checks"])
        ctrl = read(rid,"fixed.json")
        assert set(ctrl)==set(list(SETS)[part::2])
        for c,n in ctrl.items():
            assert n["digest"]==min(x["reference_sha256"] for x in q if x["category"]==c)
            check(n)
        order = [i for i,r in enumerate(q) if r["category"] in ctrl]
        previous = read_jsonl(parent_file(h["prior"],"guide.jsonl"))
        current = read_jsonl(parent_file(rid,"recenter.jsonl"))
        for i,z,b in zip(order,current,previous,strict=True):
            expired()
            u,a = data[i]
            c = u["category"]
            assert z["ticket"]==b["ticket"]==u["ticket"]==q[i]["ticket"]
            assert z["digest"]==b["digest"]==q[i]["sha256"]
            assert z["template"]==ctrl[c]["template"]==b["templates"]["middle"]
            y = targets(u)
            mid = check(z)
            orig = a["mean"]["middle"]
            same += int(side(c,mid)==side(c,orig))
            exact += int(mid==orig)
            responses = {"guide":[a["mean"][f"line0.{k}"] for k in ALL],
                "reverse":[a["mean"][f"line1.{k}"] for k in ALL],"hold":[mid]*len(ALL),
                **z["arms"],**{"normal_"+t:s for t,s in ctrl[c]["arms"].items()}}
            p = {k:[side(c,v) for v in seq] for k,seq in responses.items()}
            p["inward"] = [axis(50,k) for k in ALL]
            work = {k:dict(tokens=sum(len(z["tokens"]) for z in seq),caps=sum(z["stop"]!="eos" for z in seq))
                    for k,seq in responses.items()}
            assert i not in grid
            grid[i] = u,y,p,work
    assert len(grid)==72
    return m,[grid[i] for i in range(len(grid))],dict(old_checks=len(old_checks),checks=len(checks),
                 top=sum(x["top_match"] for x in checks),error=max(x["diff"] for x in checks),
                 middle_exact=exact,middle_side=same)


def pairs(data,y,p):
    """At a given line, distinguish two photographs of the same product with the same named defect."""
    count = Counter(dict(opposite=0,both_right=0,both_wrong=0,tie=0,unknown=0))
    for i,(a,*_) in enumerate(data):
        for j,(b,*_) in enumerate(data[:i]):
            if a["category"]!=b["category"] or a["kind"]!=b["kind"]:
                continue
            for k in range(len(ALL)):
                if k==MID or min(y[i,k],y[j,k])<0 or y[i,k]==y[j,k]:
                    continue
                count["opposite"] += 1
                if min(p[i,k],p[j,k])<0:
                    count["unknown"] += 1
                elif p[i,k]==p[j,k]:
                    count["tie"] += 1
                elif p[i,k]==y[i,k]:
                    count["both_right"] += 1
                else:
                    count["both_wrong"] += 1
    assert sum(count.values())==2*count["opposite"]
    return dict(count)


def evaluate(m,data):
    lines,stable,comparison,zones,binding,work = [],[],[],[],[],[]
    for group in ("all","x","y",*SETS):
        expired()
        segment = [z for z in data if group in ("all",z[0]["axis"],z[0]["category"])]
        y = np.array([z[1] for z in segment])
        v = y>=0
        predictions = {a:np.array([z[2][a] for z in segment]) for a in segment[0][2]}
        prior = predictions["inward"]
        for a,p in predictions.items():
            base = dict(model=m,group=group,photos=len(y),arm=a)
            stable.append(dict(**base,**regime(p,y)))
            binding.append(dict(**base,**pairs(segment,y,p)))
            if a in segment[0][3] and group=="all":
                work.append(dict(**base,**{k:sum(z[3][a][k] for z in segment) for k in ("tokens","caps")}))
            for label,subset in ZONES.items():
                if group not in ("all","x","y") and label!="off":
                    continue
                use = v&np.isin(ALL,subset)[None,:]
                minority = use&(prior!=y)&(prior>=0)
                good = p==y
                zones.append(dict(**base,region=label,**metrics(p,y,use),
                                away=minority.sum(),away_hit=(good&minority).sum()))
                if label!="off" or a not in MODES:
                    continue
                for ref in ("hold","guide","normal_"+a,"pool"):
                    if a==ref:
                        continue
                    b = predictions[ref]
                    prior_good = b==y
                    gain = good&~prior_good&use
                    loss = prior_good&~good&use
                    comparison.append(dict(**base,reference=ref,n=use.sum(),gain=gain.sum(),loss=loss.sum(),
                         from_omission=(gain&(b<0)).sum(),to_omission=(loss&(p<0)).sum(),
                         changed=((p!=b)&use).sum(),both_correct=(good&prior_good&use).sum()))
            if group in ("all","x","y"):
                for i,k in enumerate(ALL):
                    mask = v[:,i]
                    lines.append(dict(**base,line=k,clear0=(y[:,i]==0).sum(),clear1=(y[:,i]==1).sum(),
                                  **metrics(p[:,i],y[:,i],mask)))
    return lines,stable,comparison,zones,binding,work


def main():
    ids = parents()
    m,data,audit = observations(ids)
    scores = evaluate(m,data)
    for name,t in zip(("lines","switch","moves","zones","contrast","work"),scores,strict=True):
        table(name+".csv",t)
    dump_metrics([metric("recenter "+m,"mmad",x["arm"],"correct both when required to change",
             x["switch_both"],"count","switch.csv") for x in scores[1] if x["group"]=="all"])
    save("summary.json",dict(inputs=ids,model=m,n=len(data),**audit))


if __name__=="__main__":
    main()
