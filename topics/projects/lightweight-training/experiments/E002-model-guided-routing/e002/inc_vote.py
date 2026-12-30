"""P4. Pair single-pass geometric evidence with log probabilities aligned across real mirror views."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import torch
from .cohort import read_lines,view_key
from .config import digest
from .features import TAPS
from .inc_place import vote,QUADS
from .inc_search import signal
from .inc_score import load
from .inc_parent import emit
from .runlog import write_json
from .scoring import NONE
from .signals import topk_stable


def predictions(z,x):
    one=z["I"]
    assert one["actual"] in (*QUADS,NONE)
    pred={"model":one["forced"],"mirrors":z["c"]["forced"]}
    for name,dev in [("h24",x["dev"][TAPS.index(24)]),("g24",signal(x,"g24"))]:
        first,counts=vote(topk_stable(dev,24))
        if name=="h24":
            assert one["vote"]==first
        pred[name]=first
        for key,source in (("model","I"),("mirrors","c")):
            scores=z[source]["scores"]
            mixed={q:scores[q]+math.log1p(c) for q,c in zip(QUADS,counts)}
            pred[key+"+"+name]=max(QUADS,key=mixed.get)
    return pred


def run(source,mirror,parent_index,out):
    report=load(mirror)
    assert report["status"]=="passed"
    for path,record in report["files"].items():
        assert digest(path)==record["sha256"]
    pairs={z["pair_id"]:z for z in read_lines(source/"data/pairs.jsonl")}
    valid={(q["pair_id"],q["role"]):q["truth_semantic"] for q in read_lines(source/"data/questions.jsonl")
           if q["kind"]=="location"}
    assert {p for p,s in valid if s=="visible"}=={v["pair_id"] for v in report["cases"]}
    hashes=load(parent_index)
    records=[]
    for c in report["cases"]:
        pid=c["pair_id"]
        pair=pairs[pid]
        assert pair["product"]==c["product"] and c["quadrant"]==valid[pid,"visible"]
        for side in ("visible","normal"):
            view=pair[side]["view_id"]
            rel="features/qwen/"+view_key(view)+".pt"
            file=source/rel
            assert hashes[rel]==digest(file)
            x=torch.load(file,map_location="cpu",weights_only=True)
            assert x["view_id"]==view and x["support"]=="R1" and x["support_view_id"]==pair["support"]["R1"]
            truth=valid[pid,side]
            actual=c[side]["I"]["actual"]
            for mode,choice in predictions(c[side],x).items():
                said=choice if actual!=NONE else NONE
                records.append(dict(pair_id=pid,product=c["product"],camera=c["camera"],area=c["area"],role=side,
                    arm=mode,truth=truth,raw=actual,gated=said,forced=choice,
                    rank=int(choice==truth),correct=int(said==truth),raw_correct=int(actual==truth)))
    index={(z["pair_id"],z["role"],z["arm"]):z for z in records}
    assert len(index)==len(records)
    groups=defaultdict(list)
    for z in records:
        groups[z["role"],z["arm"]].append(z)
    table=[]
    for (s,arm),rows in sorted(groups.items()):
        a=dict(role=s,arm=arm,n=len(rows),forced=sum(z["rank"] for z in rows),gated=sum(z["correct"] for z in rows))
        for reference in ("raw","h24","g24","mirrors"):
            deltas=defaultdict(int)
            gain=loss=0
            for z in rows:
                y=z["raw_correct"] if reference=="raw" else index[z["pair_id"],s,reference]["correct"]
                gain+=z["correct"]>y
                loss+=z["correct"]<y
                deltas[z["product"]]+=z["correct"]-y
            a.update({reference+"_gain":gain,reference+"_loss":loss,reference+"_up":sum(v>0 for v in deltas.values()),
                      reference+"_down":sum(v<0 for v in deltas.values()),reference+"_without_best":gain-loss-max(deltas.values())})
        table.append(a)
    emit(out/"cases.csv",records)
    emit(out/"main.csv",table)
    write_json(out/"audit.json",dict(source=str(source),mirror=digest(mirror),index=digest(parent_index),
               module=digest(__file__),manifest=digest(source/"data/MANIFEST.sha256"),
               sha={p.name:digest(p) for p in out.glob("*.csv")}))
    print(len(records),"diagnostic records",len(groups),"conditions")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","mirror","parent-index","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    run(**vars(parser.parse_args()))
