"""Frozen 28-row H16 cascade, including a standard-library evidence replay.

A Gate is fixed *before* evaluating an image. Product/support indices are only
used to look up a held-out research fold, never by inspect_image or decide.
The diagnostic margin on a stopped image is from a separate full run.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class Gate:
    g16_median: float
    m_mean: float
    m_sd: float
    g16_mean: float
    g16_sd: float
    original_t10: float

    def __post_init__(self):
        if not all(map(isfinite,vars(self).values())) or min(self.m_sd,self.g16_sd) <= 0:
            raise ValueError("invalid calibration")

    @classmethod
    def from_row(cls,row):
        return cls(**{k:float(row[k]) for k in cls.__annotations__})

    def keep(self,g):
        if not isfinite(g):
            raise ValueError("nonfinite early score")
        return g >= self.g16_median

    def score(self,g,m):
        if not isfinite(g) or not isfinite(m):
            raise ValueError("nonfinite late input")
        return (m-self.m_mean)/self.m_sd + (g-self.g16_mean)/self.g16_sd

    def decide(self,g,m=None):
        if not self.keep(g):
            if m is not None:
                raise ValueError("early exit must skip the binary call")
            return False
        if m is None:
            raise ValueError("continuation needs a model margin")
        return self.score(g,m) > self.original_t10

    def rules(self):
        return {"boundary":{"fixed28":self.g16_median},
                "core12.pool":{"mean":[self.m_mean,self.g16_mean],
                               "sd":[self.m_sd,self.g16_sd],"t":self.original_t10}}


def prompts(menu):
    """The caller supplies the visible A-I order, expressed as defect codes."""
    from .config import load_pilot
    from .questions import body, TYPE_OPTIONS
    if tuple(menu)!=tuple("ABCDEFGHI") or set(menu.values())!=set(TYPE_OPTIONS):
        raise ValueError("expected one permutation of the nine type options")
    n=load_pilot()["qa"]["max_new_tokens"]
    return {q:dict(kind=q,options={k:TYPE_OPTIONS[v] for k,v in options.items()},
                   max_new_tokens=n[q],body=body(q,options))
            for q,options in (("binary",{}),("type",menu))}


def prepare_reference(host,path):
    """Compute once per normal reference. Keep this result on host.device."""
    import torch
    from .images import load
    with torch.no_grad():
        return host.features(*load(path,host.device),taps=(16,24))


def inspect_image(host,query_path,ref,menu,gate):
    """Single image, single normal support, no precomputed query intermediates.

    Binary/type answers remain raw. The external alarm can disagree with the
    binary answer. Quadrant is a geometric vote, not a generated answer.
    """
    import torch
    from .config import load_pilot
    from .images import load
    from .inc_hot import serve
    if host.lm.prefix != load_pilot()["qa"]["prefix"]:
        raise ValueError("unexpected prompt prefix")
    with torch.no_grad():
        result,_,_=serve(host,load(query_path),ref,gate.rules(),"fixed28",prompts(menu))
    binary=result["binary"]
    m=None if binary is None else binary["scores"]["Yes"]-binary["scores"]["No"]
    if (gate.decide(result["g"],m)!=result["alarm"] or
            result["depth"]!=(16 if binary is None else 32) or
            result["alarm"]!=(result["type"] is not None)):
        raise ValueError("cascade mismatch")
    return result


def read(folder,name):
    meta=json.loads((folder/"manifest.json").read_bytes())["outputs"][name]
    f=folder/(name+".csv")
    if sha256(f.read_bytes()).hexdigest()!=meta["sha256"]:
        raise ValueError(f"content mismatch {name}")
    with f.open(encoding="utf-8",newline="") as inp:
        data=list(csv.DictReader(inp))
    if len(data)!=meta["records"]:
        raise ValueError(f"length mismatch {name}")
    return data


def folds(folder):
    rows=read(folder,"candidate-folds")
    by={(z["product"],z["support"]):Gate.from_row(z) for z in rows}
    if (len(rows)!=36 or len(by)!=36 or len({p for p,_ in by})!=18 or
            {s for _,s in by}!={"R1","R2"} or any(z["n_fit"]!="340" for z in rows)):
        raise ValueError("expected 18 products x two supports")
    return by


def verify(folder):
    by=folds(folder)
    seen=set()
    lost={"R1":0,"R2":0}
    saved={"R1":0,"R2":0}
    for z in read(folder,"candidate-examples"):
        s=z["support"]
        k=(s,z["pair_id"],z["role"])
        if k in seen:
            raise ValueError("duplicate case")
        seen.add(k)
        gate=by[z["product"],s]
        g,m=float(z["g16"]),float(z["audit_m"])
        keep=gate.keep(g)
        alarm=gate.decide(g,m if keep else None)
        baseline=gate.score(g,m)>gate.original_t10
        if (int(keep),int(alarm),int(baseline))!=tuple(int(z[c]) for c in ("binary_call","alarm","always")):
            raise ValueError(f"decision mismatch {k}")
        if baseline and not alarm:
            (lost if z["role"]=="visible" else saved)[s]+=1
    if (list(lost.values()),list(saved.values()))!=([8,8],[13,3]):
        raise ValueError("expected all W losses and removed false positives")
    return dict(folds=len(by),examples=len(seen),lost=lost,removed_fp=saved)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",type=Path,required=True)
    print(json.dumps(verify(parser.parse_args().verify),sort_keys=True))
