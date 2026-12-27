"""S109. Exact observed-budget policies with the unmodified paired evaluator."""
from __future__ import annotations

from collections import Counter,defaultdict
import csv
from pathlib import Path
import sys

from control import E, get, put
from designs import P,M,FULL,AP
from budget_source import ACTIONS, PARENT, lookup
from budget_anchors import RAW, plan, independent
from budget_verify import BOUNDS, UNIFORM
import paired
from runio import rows
from study import path_for,select_paths,check_stop
from verify_run import readlines

SHORT="b109_short"
DYNAMIC={"b109_H_short":"H","b109_L_short":"L"}
BASE=[PARENT,*ACTIONS.values(),P,M,FULL,AP,"ag","uniform","A192"]
FIXED={ACTIONS["L"]:"L",ACTIONS["H"]:"H","uniform":"U"}
ALL=[*DYNAMIC,SHORT,*RAW,*BASE]
PAIRS=[(a,b) for a in DYNAMIC for b in ALL if a!=b]
PAIRS.extend((SHORT,b) for b in [PARENT,P,M,*DYNAMIC,*RAW])
PAIRS.extend((a,b) for a in RAW for b in [PARENT,P,M])
PAIRS.extend(zip(RAW[:3],[*ACTIONS.values(),"uniform"],strict=True))


def design():
    d=dict(arms=ALL,pairs=[list(t) for t in dict.fromkeys(PAIRS)],
           factorials={"fixed_action_length":[RAW[0],ACTIONS["L"],RAW[1],ACTIONS["H"]],
                       "shorten_low_high":[PARENT,"b109_L_short","b109_H_short",SHORT]},
           budgets={**{a:0 if a==FULL else 192 for a in BASE},**dict.fromkeys([SHORT,*RAW[:3]],72),
                    **{a:[72,192] for a in DYNAMIC},
                    **{a:{d:values[j] for d,values in BOUNDS.items()} for j,a in enumerate(RAW[3:])}})
    paired.design(d)
    return d


def verify(sample,r,a,k,order=None):
    assert all(r[field]==sample[field] for field in ("id","role","sha256"))
    assert r["arm"]==a and r["score"]==r["yes"]-r["no"] and max(r["yes"],r["no"])<=0
    assert -1e5<r["score"]<1e5 and r["branch"]
    if a in FIXED:
        assert r["action"]==a and r["branch"]=="single"
    elif a in RAW:
        assert r["action"]==ACTIONS.get(r["branch"],"uniform")
    assert r["selected"]==sorted(set(r["selected"])) and len(r["selected"])==k
    assert r["k"]==(k or 576) and all(type(i) is int and 0<=i<576 for i in r["selected"])
    if order is not None:
        assert r["order"]==order and r["selected"]==sorted(order)
    if sample["label"]:
        target=sample["target"][0]
        assert r["defect"]==len(target) and r["hit"]==(len(set(target)&set(r["selected"])) if k else len(target))
    else:
        assert r["defect"] is r["hit"] is None


def value(sample,row):
    if sample["role"]=="calibration":
        return row["score"]
    # R01's "single" names the execution path. Use the same action label at both lengths.
    branch=FIXED.get(row["arm"],row["branch"])
    return (row["score"],branch,row["hit"],row["defect"],
            sum(1<<i for i in row["selected"]) if row["selected"] else None)


def load(pred_tags,index):
    data=rows(["A","calibration"])
    samples={s["id"]:s for s in data}
    assert len(data)==len(samples)==12221
    rank=lookup(path_for(index,"out/choices.jsonl"),samples)
    assert pred_tags[:2]==["R01","R69"] and len(pred_tags)==3
    pred={a:{} for a in ALL}
    sizes={a:{} for a in ALL}
    for tag,expected in zip(pred_tags,(set(BASE[1:]),{PARENT},set(RAW)),strict=True):
        for p in select_paths([tag]):
            check_stop()
            for r in readlines(p):
                a=r["arm"]
                if a not in expected:
                    continue
                sid=r["id"]
                s,g=samples[sid],rank[sid]
                assert sid not in pred[a] and g["sha256"]==s["sha256"] and g["role"]==s["role"]
                b=g["branch"]
                order=None
                if a in RAW:
                    u,k=plan(s["dataset"],b)[a]
                    assert r["branch"]==u and r["gate"]==b
                    order=UNIFORM if u=="U" else g[u][:k]
                else:
                    k=0 if a==FULL else 192
                    if a==PARENT:
                        assert r["branch"]==b
                        order=g[b]
                    elif a in ACTIONS.values():
                        order=g[FIXED[a]]
                verify(s,r,a,k,order)
                pred[a][sid]=value(s,r)
                sizes[a][sid]=k or 576
    for s in data:
        sid=s["id"]
        b=rank[sid]["branch"]
        a=RAW[0 if b=="L" else 1]
        x=pred[a][sid]
        if s["role"]=="A":
            assert x[1]==b and not x[4]&~pred[PARENT][sid][4]
        y=pred[PARENT][sid]
        pred[SHORT][sid]=x
        sizes[SHORT][sid]=72
        for out,side in DYNAMIC.items():
            pred[out][sid]=x if side==b else y
            sizes[out][sid]=72 if side==b else 192
    assert all(r.keys()==samples.keys() for r in pred.values())
    return samples,pred,sizes,rank


def costs(samples,sizes,rank):
    timed={s["id"] for s in rows(["latency_A"])}
    assert len(timed)==200 and timed<=samples.keys() and all(samples[k]["role"]=="A" for k in timed)
    out=[]
    for d in ("VisA","MVTec","combined"):
        for pool in ("A","latency_A","calibration"):
            ids=[i for i,s in samples.items() if (d=="combined" or s["dataset"]==d) and
                 ((pool=="latency_A" and i in timed) or s["role"]==pool)]
            assert ids
            for a,t in sizes.items():
                counts=Counter(t[k] for k in ids)
                n=len(ids)
                mean=lambda fn: sum(count*fn(k) for k,count in counts.items())/n
                out.append(dict(dataset=d,pool=pool,arm=a,n=n,low=sum(rank[k]["branch"]=="L" for k in ids),
                                rows_min=min(counts),rows_max=max(counts),k72=counts[72],k192=counts[192],
                                k_avg=mean(lambda k:k),lm_layer_rows_avg=mean(lambda k:28*(k+37)),
                                lm_dense_pairs_avg=mean(lambda k:28*(k+37)**2),projected_avg=mean(lambda k:k+37),
                                distribution="|".join(str(k)+"x"+str(counts[k]) for k in sorted(counts))))
            if pool=="A" and d!="combined":
                for a,b in DYNAMIC.items():
                    v=sum(sizes[a][i] for i in ids)
                    low,high=("b109_"+b+suffix for suffix in ("lo","hi"))
                    assert sum(sizes[low][i] for i in ids)<v<sum(sizes[high][i] for i in ids)
    return out


def main(path):
    st=get(path)
    cfg=st["config"]
    assert independent()==cfg["normal_match"]
    d=get(E/cfg["design"])
    assert d==design()
    samples,pred,sizes,rank=load(cfg["pred"],cfg["index"])
    check_stop()
    out=path.parent/"out"
    out.mkdir()
    with (out/"cases.jsonl").open("x") as cases:
        summary,details=paired.quality(samples,pred,d,cases)
    summary.update(timing=[],ratios=[],seed=42,resamples=2000,split="A",design=d,
                   selected_counts=d["budgets"],ignored_prediction_rows={})
    assert set(r["arm"] for r in summary["quality"])==set(ALL)
    points={(r["dataset"],r["arm"]):r["numerator"] for r in summary["quality"]}
    for a,tag,ref in [(x,"S01",x) for x in BASE[1:]]+[(PARENT,"S66","r66_typical_uen_mad")]:
        rows0=get(path_for(tag,"out/summary.json"))["quality"]
        hit=[r for r in rows0 if r["arm"]==ref]
        assert len(hit)==2 and all(r["numerator"]==points[r["dataset"],a] for r in hit)
    report=costs(samples,sizes,rank)
    with (out/"cost.csv").open("x") as stream:
        w=csv.DictWriter(stream,report[0],lineterminator="\n")
        w.writeheader()
        w.writerows(report)
    paired.write(out/"details.json",details)
    paired.write(out/"summary.json",summary)
    put(out/"audit.json",dict(samples=st["samples"],parents=st["receipts"],evaluator=st["code"]["paired.py"],
           predictions=sum(len(v) for v in pred.values()),arms=len(ALL),size_audits=len(report),
           control_endpoints=2*len(BASE),summary=paired.digest(out/"summary.json")),new=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
