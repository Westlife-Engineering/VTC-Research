"""OG01. Use normal photographs only to predict a change in answer preference under compression."""
import json
import sys
import time

from PIL import Image
import torch

from amend.design import LETTERS,questions
from amend.read import CAP
from amend.panel import SETS
from attentionqa.mass import representation
from common import OUT,expired,save,sha
from engine import tensor_hash
from fruitqa.read import setup,templates
from multitask.panel import rgb
from multitask.precision import recover
from multitask.release import manifest
from scorecard import parents

SEED = "OG01/27dec"
K = 4
ARMS = ("full","mean")


def panel():
    mm = manifest()
    invalid = {r["sha256"] for r in mm if r["status"]!="normal"}
    used = set()
    out = []
    for c in SETS:
        pool = [r for r in mm if r["category"]==c and r["status"]=="normal" and r["source"]=="MVTec-AD"]
        g = []
        for r in sorted(pool,key=lambda r:sha((SEED+r["sha256"]).encode())):
            x = r["sha256"]
            if x in used or x in invalid:
                continue
            g.append(dict(source=c,image=r["image"],sha256=x))
            used.add(x)
            if len(g)==K:
                break
        assert len(g)==K
        out += g
    return out+[dict(source="gray",sha256=sha(bytes([127])*392*392*3))]


def prompts(c):
    return {k:q for k,q in questions(c).items() if not k.startswith("edit")}


@torch.inference_mode()
def main():
    model, = sys.argv[1:]
    ids = parents()
    rows = panel()
    e,rd = setup(model,ids,tuple(LETTERS))
    qs = {c:prompts(c) for c in SETS}
    begin = time.monotonic()
    with (OUT/"normals.jsonl").open("x") as handle:
        for i,r in enumerate(rows):
            expired()
            im = rgb(r) if r["source"]!="gray" else Image.new("RGB",(392,392),(127,127,127))
            if r["source"]=="gray":
                assert sha(im.tobytes())==r["sha256"]
            p = e.prepare(im,392,taps=(16,),prompt=qs["bottle"]["kind0"])
            repaired = recover(e,p)
            by = {}
            for c,q in qs.items():
                ts = templates(e,p,im,q.values(),True,LETTERS,not i)
                output = dict(template=[t["template"] for t in ts])
                for arm in ARMS:
                    v,ix = representation(p["visual"],arm)
                    name = "recovered" if arm=="full" and repaired else arm
                    check = (0,2,5) if not i else ()
                    out = rd.run(p,ts,v,ix,name,check,CAP)
                    output[arm] = dict(zip(q,out,strict=True))
                by[c] = output
            trace = dict(source=r["source"],sha256=r["sha256"],native=tensor_hash(p["visual"]),
                      repaired=repaired,responses=by)
            print(json.dumps(trace,allow_nan=False,separators=(",",":")),file=handle,flush=True)
            print(i+1,len(rows),rd.calls,round(time.monotonic()-begin,2))
    assert rd.calls==len(rows)*len(qs)*2
    save("summary.json",dict(inputs=ids,model=model,n=len(rows),seed=SEED,k=K,arms=ARMS,questions=qs,
          cap=CAP,tokens=rd.ids,checks=rd.checks,calls=rd.calls,peak=[torch.cuda.max_memory_allocated(i)
          for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
