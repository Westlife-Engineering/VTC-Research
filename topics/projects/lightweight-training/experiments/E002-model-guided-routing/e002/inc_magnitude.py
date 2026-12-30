"""V4. Test whether reducing the size of a real U change changes binary discrimination.

C1 and V4 have identical physical end points. Only this operator sees the
paired magnitude from V2. The intervention is not a one-shot method.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import inc_magnitude_op as op, inc_recipient as base, inc_response as v
from .config import digest, EXP
from .inc_fuse import read, require, sha

FILES = sorted(set(base.FILES+["e002/"+k+".py" for k in
                              ("inc_magnitude","inc_magnitude_op","inc_response","inc_fuse_stats")]))


def index(rows):
    data = {}
    for z in rows:
        if z["tap"]!="z":
            continue
        key = m,s,i = z["model"],z["support"],z["pair_id"]
        require(i and m in base.MODELS and s in ("R1","R2") and key not in data,"V2 index")
        amps = {k:float(z[k]) for k in ("Tv","Pv","Tn","Pn")}
        a = np.array([[[amps["Tv"],amps["Pv"]],[amps["Tn"],amps["Pn"]]]])
        x = v.responses(a)
        delta = float(z["delta"])
        require(delta==x["delta"][0] and float(z["Zv"])==x["Zv"][0] and float(z["Zn"])==x["Zn"][0],
                "V2 ratio mismatch")
        data[key] = delta,amps
    return data


class Magnitude:
    name = "magnitude"
    fields = ("A","dose2")
    arms = ("x","r","h","b","f","d")

    def __init__(self,root):
        self.proof = {}
        f = root/"summary/response"
        meta = json.loads(read(f/"audit.json",self.proof))
        raw = read(f/"cases.csv",self.proof)
        require(meta["sha"]["cases.csv"]==sha(raw) and meta["stage"]=="response" and meta["n"]==351
                and meta["manifest"]==base.X_MANIFEST and meta["module"]==digest(v.__file__),"V2 inputs")
        self.values = index(csv.DictReader(raw.decode().splitlines(),strict=True))
        require(len(self.values)==4*351 and len({k[2] for k in self.values})==351,"V2 coverage")

    def header(self,source,pairs,s,model,files=None):
        return dict(schema="V4-v1",manifest=base.X_MANIFEST,model=model,support=s,source=str(source),
                    pairs=digest(pairs),arms=list(self.arms),regions=list(base.REGIONS),
                    parent=base.header(source,pairs,s,model,files),
                    sources=self.proof,fixed_log=-.08,
                    files={k:digest(EXP/k) if files is None else files[k] for k in FILES})

    def parameters(self,q,m,s,region):
        require(q["role"] in ("visible","normal") and region in base.REGIONS,"pair side")
        delta,amps = self.values[m,s,q["pair_id"]]
        return delta,amps[region.upper()+q["role"][0]]

    def build(self,x,y,cells,q,m,s,region):
        return op.build(x,y,cells,*self.parameters(q,m,s,region))

    def validate(self,witness,cells,x,y,q,m,s,region):
        return op.validate(witness,cells,x,y,*self.parameters(q,m,s,region))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=("R1","R2"),required=True)
    p.add_argument("--model",choices=base.MODELS,required=True)
    args=p.parse_args()
    base.run(**vars(args),study=Magnitude(args.source.parent))
