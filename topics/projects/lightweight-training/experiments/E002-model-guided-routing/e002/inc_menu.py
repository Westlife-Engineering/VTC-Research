"""Semantic (not letter) stability after counterbalancing the visible answer menu."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from .cohort import read_lines
from .config import digest
from .inc_parent import emit
from .inc_stats import read
from .questions import reordered
from .runlog import write_json
from .scoring import NONE


def semantic(question,z,prefix):
    truth=question["truth_semantic"]
    letter=z[prefix+"_pred"]
    answer=question["menu"].get(letter,"invalid")
    assert question["truth_letter"]==z[prefix+"_truth"]
    assert int(answer==truth)==int(z[prefix])
    return answer


def compare(question,code,z,y,d):
    kind=question["kind"]
    s="V" if question["role"]=="visible" else "N"
    p=s+"_"+kind
    a,b=semantic(question,z,p),semantic(reordered(question),y,p)
    truth=question["truth_semantic"]
    assert set(question["menu"].values())==set(reordered(question)["menu"].values())
    assert all(question["menu"][k]!=reordered(question)["menu"][k] for k in question["menu"])
    assert question["product"]==z["product"]==y["product"]==d["product"]
    out=dict(product=z["product"],pair_id=z["pair_id"],camera=z["camera"],code=code,
             kind=kind,side=s,truth=truth,actual=a,rotated=b)
    out.update(n=1,valid_both=int("invalid" not in (a,b)),
               valid_same=int(a==b!="invalid"),same_letter=int(bool(z[p+"_pred"]) and z[p+"_pred"]==y[p+"_pred"]),
               invalid_any=int("invalid" in (a,b)),tie_any=int(bool(int(z[p+"_tie"])+int(y[p+"_tie"]))),
               base=int(a==truth),shift=int(b==truth),both=int(a==b==truth),
               gain=int(a!=truth==b),loss=int(b!=truth==a),
               gate_flip=int((a==NONE)!=(b==NONE)),both_concrete=int(all(w not in ("invalid",NONE) for w in (a,b))),
               change_concrete=int(a!=b and all(w not in ("invalid",NONE) for w in (a,b))))
    if kind=="location":
        vote=d[s.lower()+"_loc"]
        assert vote in question["menu"].values() and vote!=NONE
        first,second=[vote if float(t[p+"_gate"])>0 else NONE for t in (z,y)]
        out.update(grid_base=int(first==truth),grid_shift=int(second==truth),grid_both=int(first==second==truth),
                   grid_gain=int(first==second==truth and not out["both"]),
                   grid_loss=int(first!=truth or second!=truth)*out["both"])
    if s=="V":
        out.update(rank_base=int(z[kind+"_rank1"]),rank_shift=int(y[kind+"_rank1"]),
                   rank_both=int(z[kind+"_rank1"])*int(y[kind+"_rank1"]))
    return out


def group(rows,keys):
    bins=defaultdict(list)
    for z in rows:
        bins[tuple(z[k] for k in keys)].append(z)
    for values,g in sorted(bins.items()):
        assert len({(z["pair_id"],z["kind"],z["side"]) for z in g})==len(g)
        summary=dict(zip(keys,values))
        for k,v in g[0].items():
            if isinstance(v,int):
                summary[k]=sum(z[k] for z in g)
        assert summary["base"]==summary["loss"]+summary["both"]
        assert summary["shift"]==summary["gain"]+summary["both"]
        yield summary


def evaluate(source,cases,direct,out):
    arms=sorted({z["arm"][:-6] for z in csv.DictReader(cases.open()) if z["arm"].endswith(".shift")})
    assert arms
    by=read(cases,arms+[a+".shift" for a in arms])
    geo=read(direct,["qwen.h24.24"])["qwen.h24.24"]
    qs=source/"data/questions.jsonl"
    prompts=[q for q in read_lines(qs) if q["kind"]!="binary"]
    assert len(set(q["question_id"] for q in prompts))==len(prompts)
    rows=[]
    for arm in arms:
        base,shift=by[arm],by[arm+".shift"]
        assert set(base)==set(shift)==set(geo)
        for q in prompts:
            pid=q["pair_id"]
            row=compare(q,base[pid]["code"],base[pid],shift[pid],geo[pid])
            rows.append(dict(arm=arm,**row))
    emit(out/"cases.csv",rows)
    for name,additional in [("main",[]),("by_product",["product"]),("by_truth",["truth"])]:
        emit(out/(name+".csv"),list(group(rows,["arm","kind","side",*additional])))
    write_json(out/"audit.json",dict(inputs={str(p):digest(p) for p in (cases,qs,direct)},module=digest(__file__),
        arms=arms,n=len(rows),sha={p.name:digest(p) for p in out.glob("*.csv")}))
    print(len(rows),"paired choice records",len(arms),"arms")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","cases","direct","out"):
        parser.add_argument("--"+name,required=True,type=Path)
    a=parser.parse_args()
    evaluate(a.source,a.cases,a.direct,a.out)
