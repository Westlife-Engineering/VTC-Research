"""Read out quadrant preferences with the original decision to name a quadrant held fixed."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np
from .config import digest
from .inc_place import QUADS
from .inc_parent import emit
from .runlog import write_json

NONE="no-visible-defect"


def rankings(original,control,vote,counts):
    assert set(original)==set(control)==set(QUADS)|{NONE} and sum(counts)==24
    p=np.array([original[k] for k in QUADS])
    ref=np.array([control[k] for k in QUADS])
    order=np.log((np.asarray(counts,dtype=float)+1)/28.)
    assert counts[QUADS.index(vote)]==max(counts)
    choices=dict(model=p,reference=ref,centered=p-ref,geom=order,combined=p+order,centered_geom=p-ref+order)
    return {k:vote if k=="geom" else QUADS[int(np.argmax(scores))] for k,scores in choices.items()}


def evaluate(data,folder):
    entries=json.loads(data.read_text())
    assert entries["status"]=="passed"
    detail=[]
    for c in entries["cases"]:
        for variant in ("base","shift"):
            for s in ("normal","visible"):
                cells=c[s+"_counts"]
                base=c[variant][s]["intact"]
                alt=c[variant][s]["support"]
                actual=base["actual"]
                assert actual==NONE or actual in QUADS
                target=NONE if s=="normal" else c["paired_quadrant"]
                for method,choice in rankings(base["scores"],alt["scores"],c[s+"_vote"],cells).items():
                    said=NONE if actual==NONE else choice
                    detail.append(dict(pair_id=c["pair_id"],product=c["product"],camera=c["camera"],area=c["area"],
                                variant=variant,role=s,method=method,raw=actual,answer=said,target=target,concrete=choice,
                                rank=int(choice==target),correct=int(said==target),raw_correct=int(actual==target)))
    groups=defaultdict(list)
    for x in detail:
        groups[x["variant"],x["role"],x["method"]].append(x)
    table=[]
    for (var,side,name),rows in groups.items():
        freq=Counter(x["concrete"] for x in rows)
        groups_correct=Counter(x["product"] for x in rows if x["correct"])
        groups_base=Counter(x["product"] for x in rows if x["raw_correct"])
        products=sorted({x["product"] for x in rows})
        gains=sum(x["correct"]>x["raw_correct"] for x in rows)
        losses=sum(x["correct"]<x["raw_correct"] for x in rows)
        table.append(dict(variant=var,role=side,arm=name,n=len(rows),concrete=sum(x["rank"] for x in rows),
                          gated=sum(x["correct"] for x in rows),rescues=gains,losses=losses,
                          products_up=sum(groups_correct[p]>groups_base[p] for p in products),
                          products_down=sum(groups_correct[p]<groups_base[p] for p in products),
                          **{k:freq[k] for k in QUADS}))
    emit(folder/"cases.csv",detail)
    emit(folder/"main.csv",table)
    write_json(folder/"audit.json",dict(source=digest(data),scorer=digest(__file__),sha={f.name:digest(f) for f in folder.glob("*.csv")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    evaluate(a.data,a.out)
