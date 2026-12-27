"""OO01. Ask independently to copy, to compare, to request a retake or to identify occlusion."""
import json
import sys
import time

import torch

from batchcode.design import base,restore,SIDES
from batchcode.read import formats
from common import expired,save,OUT,parent_file,read_jsonl,sha
from engine import tensor_hash
from fruitqa.read import setup,templates
from retake.panel import load,render,LEVEL
from scorecard import parents,read

ARMS = ("full","mean","both")
WORDS = (*"0123456789","R","S","D","Yes","No","A","B","C")
CAP = 12


def prompts(d):
    qa = {z["key"]:z["prompt"] for z in d["questions"]}
    intro = ("The two white labels each carry three digits. A gray patch may hide a digit. "
             "Hidden digits can take any value from 0 to 9. ")
    out = {}
    for s in SIDES:
        out[s] = intro+f"Read the {s} label. Write only its three digits if readable, or R to request a new photo if you cannot tell."
    out["compare"] = (intro+"Are the codes the same? Write only S if identical, D if different, "
                      "or R to request a new photo if you cannot tell.")
    for s in SIDES:
        out["need_"+s] = (intro+f"Does reading the complete {s} code require a new photo? Answer Yes or No only.")
    out["need_compare"] = intro+"Do you need a new photo to decide whether the codes match? Answer Yes or No only."
    out["occlusion"] = intro+"Which label has a digit hidden? A. Left. B. Right. C. Neither. Reply with the option letter only."
    out.update({"force_"+t:qa[t] for t in ("left","right","equal")})
    assert len(set(out.values()))==len(out)==10
    return out


def elements(uid,old):
    items = load(uid)
    source = read(uid)["inputs"][0]
    assert source==read(old)["inputs"][0]
    previous = {z["image"]:z for z in read_jsonl(parent_file(old,"runs.jsonl")) if z["size"]==LEVEL}
    assert len(previous)==24
    seen = set()
    for r,d in restore(source):
        rgb = base(r)
        for g in items:
            if g["product"]!=d["product"] or g["digest"] in seen:
                continue
            prev = previous[g["origin"]]
            assert prev["selection"]==g["selection"]
            im = render(rgb,d,g)
            assert sha(im.tobytes())==g["digest"]
            seen.add(g["digest"])
            yield d,g,im,prev
    assert len(seen)==144


@torch.inference_mode()
def main():
    m = sys.argv[1]
    ids = parents()
    prev = ids[2 if m=="7B" else 1]
    assert read(prev)["model"]==m
    e,rd = setup(m,ids,WORDS)
    count = 0
    start = time.monotonic()
    ts = None
    with (OUT/"out.jsonl").open("x") as f:
        for d,g,im,earlier in elements(ids[0],prev):
            expired()
            q = prompts(d)
            p = e.prepare(im,392)
            assert torch.isfinite(p["visual"]).all()
            if ts is None:
                pr = q
                ts = templates(e,p,im,list(pr.values()),True,WORDS,True)
            assert pr==q and p["prefix"]==ts[0]["prefix"]
            row = dict(digest=g["digest"],pixel=tensor_hash(p["pixels"]),native=tensor_hash(p["visual"]),arms={})
            for k,v,ix in formats(d["xy"],p["visual"]):
                if k not in ARMS:
                    continue
                if g["mode"]=="clear":
                    assert earlier["arms"][k]["content"]==tensor_hash(v) and earlier["visual"]==row["native"]
                    assert earlier["arms"][k]["selected"]==ix.tolist()
                verify = (0,2,6,9) if count in (0,1) else ()
                z = rd.run(p,ts,v,ix,k,verify,cap=CAP)
                row["arms"][k] = dict(content=tensor_hash(v),slots=len(ix),positions=ix.tolist(),answers=dict(zip(q,z,strict=True)))
            print(json.dumps(row,separators=(",",":"),allow_nan=False,ensure_ascii=False),file=f,flush=True)
            count += 1
            if count%6==0:
                print(count,rd.calls,round(time.monotonic()-start,1))
    assert count==144 and rd.calls==432
    save("summary.json",dict(inputs=ids,prev=prev,n=count,calls=rd.calls,model=m,arms=ARMS,checks=rd.checks,
            words=WORDS,tokens=rd.ids,cap=CAP,questions=pr,keys=list(pr),lengths=[t["text"] for t in ts],
            templates=[t["template"] for t in ts],peak=[torch.cuda.max_memory_allocated(i)
                                 for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
