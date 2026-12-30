"""V5. Factorial replay of four measured attention writes into U.

All readouts use their original model, donor run, token rows and coordinates.
Only the incoming attention projection on U is clamped. A bit names its donor,
not whether the original donor had computed the earlier blocks.
"""
import argparse
from pathlib import Path

from . import inc_write_vision as vi, inc_recipient as base
from .config import digest, EXP
from .inc_fuse import require
from .runlog import tensor_digest

FILES = sorted(set(base.FILES+["e002/inc_write.py","e002/inc_write_vision.py","e002/inc_isolate_vision.py"]))
BITS = dict(zip(("x","r",*vi.BITS[1:-1]),("0000","1111",*vi.BITS[1:-1]),strict=True))


class Writes:
    name = "write"
    arms = tuple(BITS)
    fields = ("A",)

    def __init__(self):
        self.proof = {}
        self.stages = []

    def header(self,source,pairs,s,model,files=None):
        return dict(schema="V5-v1",manifest=base.X_MANIFEST,model=model,support=s,source=str(source),
                    pairs=digest(pairs),arms=BITS,regions=list(base.REGIONS),
                    parent=base.header(source,pairs,s,model,files),
                    files={k:digest(EXP/k) if files is None else files[k] for k in FILES})

    def tower(self,host,pixels,query,ad,trial,entry):
        ref,states,trace = vi.encode(host,pixels,query,ad,trial["truth"],trial["placebo"])
        require(trace["s9"]["hashes"]["a"]["z"]==entry["query_sha"],"stock replay")
        require(set(states)==set(base.REGIONS),"physical groups")
        inputs = {}
        for g in base.REGIONS:
            variants = trace["variants"][g]
            require(set(states[g])==set(BITS.values()) and
                    all(x.shape==(len(trial["readable"]),3584) and x.dtype==vi.BF and
                        tensor_digest(x)==variants[b]["u"] for b,x in states[g].items()),"physical writes")
            inputs[g] = {a:states[g][b] for a,b in BITS.items()},dict(columns=3584,variants=variants)
        return ref,inputs,trace

    def physical(self,z,entry,trial,old,item,role,fp):
        from . import inc_recipient_check as c
        ad = entry["model"]=="ad"
        trace = z["trace"]
        vi.check_trace(trace,ad,trial["truth"],trial["placebo"])
        require(trace["pixels"]==entry["query_pixels"] and
                trace["ref_pixels"]==(entry["ref_pixels"] if ad else None),"write pixels")
        frame = dict(z,trace=dict(trials=[trace["s9"]],counts=base.vision.counts(ad,[trial["placebo"]])))
        c.verify_item(frame,entry,trial,old,item,role,fp)
        for g in base.REGIONS:
            require(z["regions"][g]["witness"]["variants"]==trace["variants"][g],"write certificate")
            for tap in vi.STAGES:
                self.stages.append(dict(pair_id=z["pair_id"],view_id=z["view_id"],product=trial["product"],
                    model=z["model"],support=z["support"],region=g,role=role,tap=tap,
                    rows=len(trial["readable"])*(1 if tap=="z" else 4),**trace["stages"][g][tap]))
        return trace["counts"]

    def validate(self,witness,cells,x,y,q,m,s,region):
        variants = witness["variants"]
        require(set(variants)==set(BITS.values()) and variants["0000"]["u"]==x and variants["1111"]["u"]==y
                and x!=y and variants["0000"]["mean_abs"]==0<variants["1111"]["mean_abs"],
                "write endpoints")
        return {a:dict(sha=d["u"],A=d["mean_abs"],median_abs=d["median_abs"],changed_rows=d["changed_rows"])
                for a,b in BITS.items() for d in (variants[b],)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=("R1","R2"),required=True)
    p.add_argument("--model",choices=base.MODELS,required=True)
    args=p.parse_args()
    base.run(**vars(args),study=Writes())
