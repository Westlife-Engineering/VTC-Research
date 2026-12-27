"""NF01: move only the relative access weights, preserving all 49 visual rows."""
import json
import sys
import time

import torch
from PIL import Image

from attentionqa.mass import representation
from common import OUT,expired,save
from contrast.language import Sharded
from engine import Engine,tensor_hash
from identical.freeze import restore
from multitask.panel import rgb
from multitask.precision import recover
from multitask.release import BOX,load
from multitask.vqa import Answer,template
from reallocateqa.measure import access
from reallocateqa.plan import plan,SEED
from scorecard import parents,read

ARMS = ("mean","shrink","hot.only","cold.only","hot.both","cold.both")


def weights(z,name):
    assert name in ARMS
    w = [1.]*49
    if name=="shrink" or name.endswith(".both"):
        for group in z["coarse"]:
            for i in group:
                w[i] = .25
    if "." in name:
        for i in z[name.split(".")[0]]:
            assert w[i]==1
            w[i] = 4.
    total = sum(w)
    assert total==(49 if name=="mean" or name.endswith(".both") else 37 if name=="shrink" else 61)
    # This preserves the sum of prior weights, NOT the sum of actual attention after softmax.
    return [a*49/total for a in w]


def readout(e,rd,r,views,z,check):
    im = rgb(r).resize((392,392),Image.Resampling.BICUBIC)
    p = e.prepare(im,392,taps=(16,))
    repair = recover(e,p)
    ts = [template(e,p,im,t["prompt"],check) for t in views]
    pre, = {t["prefix"] for t in ts}
    v,ix = representation(p["visual"],"mean")
    d = dict(image=r["sha256"],visual=tensor_hash(p["visual"]),repair=repair,content=tensor_hash(v),
             selected=ix.tolist(),template=[t["template"] for t in ts],arms={})
    for name in ARMS:
        w = torch.tensor(weights(z,name),device=e.device,dtype=torch.float32)
        # access() adds log(area/4) to the keys seen by the suffix, including every decode step.
        with access(e,pre,4*w) as calls:
            seq = rd.run(p,ts,v,ix,name)
        assert len(calls)==max(len(t["tokens"]) for t in seq)
        if name=="mean" and check:
            assert seq==rd.run(p,ts,v,ix,"plain",(0,1) if not repair else ())
        d["arms"][name] = dict(answers=seq,weight=tensor_hash(w))
    return d


@torch.inference_mode()
def main():
    model,part = sys.argv[1:]
    assert model in ("3B","7B")
    ids = parents()
    frozen = ids[1 if model=="3B" else 2]
    jobs = [(d,rows) for d,rows in restore(frozen,part) if all(r["status"]=="abnormal" for r in rows)]
    boxes = load("mmad_bbox.json",BOX)
    e = Engine() if model=="3B" else Sharded(read(ids[1])["source"])
    rd = Answer(e)
    start = time.monotonic()
    with (OUT/"weights.jsonl").open("x") as f:
        for i,(d,rs) in enumerate(jobs):
            expired()
            z = plan([boxes[r["id"]] for r in rs],d["uid"])
            cases = [readout(e,rd,r,d["views"],z,not i) for r in rs]
            assert all(cases[0]["arms"][a]["weight"]==cases[1]["arms"][a]["weight"] for a in ARMS)
            print(json.dumps(dict(uid=d["uid"],design=z,cases=cases),allow_nan=False,
                             separators=(",",":")),file=f,flush=True)
            print(i+1,len(jobs),rd.calls,round(time.monotonic()-start,1))
    save("summary.json",dict(inputs=ids,model=model,frozen=frozen,n=len(jobs),part=part,tokens=rd.ids,
                             cap=8,arms=ARMS,checks=rd.checks,calls=rd.calls,seed=SEED,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
