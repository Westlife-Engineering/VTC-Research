"""F4. Locate the explicit H16.4 side score inside or outside the H24 selection."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from . import inc_fuse as fuse
from .features import TAPS
from .inc_score import load
from .inc_parent import emit
from .config import digest
from .cohort import view_key
from .runlog import write_json

ARMS=("late24.pool",)
MODES=("inside","outside","random24","random552")


def values(a,b,seed):
    key=hashlib.sha256(("E002/F4/"+seed).encode()).digest()
    order=np.random.default_rng(int.from_bytes(key[:8],"big")).permutation(576)
    ranked=np.argsort(-b,kind="stable")
    assert a.shape==b.shape==(576,) and np.isfinite(a).all() and np.isfinite(b).all()
    best=np.argsort(-a,kind="stable")[:4]
    result={}
    for name,idx in zip(MODES,(ranked[:24],ranked[24:],order[:24],order[24:])):
        selected=np.sort(a[idx])[-4:]
        result[name]=float(selected.mean())
    return result,len(set(ranked[:24])&set(best)),float(a[best].mean())


def inputs(root,parent,paths,supports,files):
    source=Path(load(root/"provenance/initial.json")["parent"]) if parent else root/"dataset"
    pairs,_,fp=fuse.cohort(source/"data",files,parent=parent)
    tables=[root/f"summary/{x}/cases.csv" for x in paths]
    z,_=fuse.tables(tables,pairs,fp,ARMS,files)
    items={x['view_id']:x for x in map(json.loads,(source/'data/items.jsonl').read_text().splitlines())}
    overlap=[]
    for sup in supports:
        audit=root/("summary/direct/audit.json" if sup=="R1" else "summary/direct2/audit.json")
        hashes=load(audit)["hashes"]
        for pid,p in pairs.items():
            scores=defaultdict(list)
            for side,role in enumerate(("visible","normal")):
                view=p[role]["view_id"]
                file=(source if parent else root/"cache")/("features" if sup=="R1" else "features-r2")/"qwen"/(view_key(view)+".pt")
                assert digest(file)==hashes[str(file)]
                x=torch.load(file,map_location="cpu",weights_only=True)
                assert x["support"]==sup and x["support_view_id"]==p["support"][sup] and x["view_id"]==view
                a,b=[x["dev"][TAPS.index(k)].float().numpy().astype(float) for k in (16,24)]
                s,count,check=values(a,b,items[view]["resized_sha256"])
                assert check==z[sup,fuse.FEATURE][pid][side]
                for name,v in s.items():
                    scores[name].append(v)
                overlap.append(dict(support=sup,pair_id=pid,role=role,overlap=count,all4=check,**s))
            for name,v in scores.items():
                z.setdefault((sup,name),{})[pid]=tuple(v)
    return pairs,z,overlap


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","parent","out"):
        p.add_argument("--"+k,type=Path,required=True)
    args=p.parse_args()
    assert not args.out.exists()
    files={}
    parent,prior,_=inputs(args.parent,True,("context","direct"),["R1"],files)
    pairs,data,overlap=inputs(args.root,False,("x1","x2","direct","direct2"),["R1","R2"],files)
    cases=[]
    for key in (fuse.FEATURE,*MODES):
        rows,_=fuse.evaluate(pairs,parent,data,prior,ARMS,["R1","R2"],key)
        cases.extend(x for x in rows if x["method"] in ("pure","m","z"))
    assert all(x["status"]=="ok" for x in cases)
    out=args.out
    out.mkdir(parents=True)
    emit(out/"cases.csv",cases)
    emit(out/"overlap.csv",overlap)
    summary,strata=fuse.summarize(cases)
    emit(out/"main.csv",summary)
    emit(out/"strata.csv",strata)
    write_json(out/"audit.json",dict(module=digest(__file__),shared=digest(fuse.__file__),sources=files,
               sha={t.name:digest(t) for t in out.glob("*.csv")}))
    print(len(cases),len(overlap))


if __name__=="__main__":
    main()
