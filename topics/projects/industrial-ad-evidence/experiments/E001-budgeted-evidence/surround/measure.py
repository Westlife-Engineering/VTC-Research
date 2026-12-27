"""NZ01. Does the proposed region suffice for each independent question?"""
import json
import sys
import time

import torch

from common import OUT,expired,save,parent_file,read_jsonl
from contrast.language import Sharded
from engine import Engine,tensor_hash
from multitask.panel import panel
from multitask.read import prepare
from multitask.vqa import Answer,template
from reallocateqa.multiread import locations
from reallocateqa.plan import pieces
from reallocateqa.measure import pooling
from scorecard import parents,read

BASE = ("own.detail","own.normal")
SIZES = dict(qr=49,rq=49,near=16,control=16,mirror=16,outer=33,bins=16,peak=16)


def coarse():
    """Contiguous 4 by 4 global coverage, symmetric around image centre."""
    cuts = (0,3,7,11,14)
    blocks = [[14*y+x for y in range(a,b) for x in range(c,d)]
              for a,b in zip(cuts,cuts[1:]) for c,d in zip(cuts,cuts[1:])]
    assert sorted(k for g in blocks for k in g)==list(range(196))
    return blocks


def variants(v,ref,z,layout):
    spans = pieces(layout["own"],"hot")
    (a,_),ix,area = pooling(v,spans)
    (b,_),iy,w = pooling(ref,spans)
    assert torch.equal(ix,iy) and torch.equal(w,area)
    keep = area==1
    out = {"own.detail":(a,ix),"own.normal":(b,ix)}
    # First letter local, second letter outer. q is query, r is reference.
    out["qr"] = (torch.where(keep[:,None],a,b),ix)
    out["rq"] = (torch.where(keep[:,None],b,a),ix)
    near = ix[keep]
    out["near"] = (v[near],near)
    out["control"] = (ref[near],near)
    inv = (195-near).flip(0)
    cells = [s[0] for s,_ in pieces(layout["mirror"],"hot") if len(s)==1]
    assert cells==inv.tolist()
    out["mirror"] = (v[inv],inv)
    out["outer"] = (a[~keep],ix[~keep])
    blocks = coarse()
    rows = torch.stack([v[g].float().mean(0).half() for g in blocks])
    out["bins"] = (rows,ix.new_tensor([g[0] for g in blocks]))
    peak = torch.argsort(z,descending=True,stable=True)[:16].sort().values
    out["peak"] = (v[peak],peak)
    assert tuple(out)==(*BASE,*SIZES)
    return out


@torch.inference_mode()
def main():
    model,source = sys.argv[1:]
    ids = parents()
    old = ids[2 if model=="7B" else 1]
    h = read(old)
    assert h["n"]==144 and h["model"]==model and h["panel"]==ids[0]
    jobs = panel(ids[0],"all",source)
    prev = {r["id"]:r for r in read_jsonl(parent_file(old,"multi.jsonl"))}
    e = Engine() if model=="3B" else Sharded(read(ids[1])["source"])
    rd = Answer(e)
    assert h["tokens"]==rd.ids
    start = time.monotonic()
    with (OUT/"cases.jsonl").open("x") as f:
        for i,r in enumerate(jobs):
            expired()
            orig = prev.pop(r["id"])
            im,p,n,z = prepare(e,r)
            design = locations(z.tolist())
            assert design==orig["design"] and orig["values"]==z.tolist()
            assert orig["visual"]==tensor_hash(p["visual"]) and orig["refvis"]==tensor_hash(n["visual"])
            assert orig["image"]==r["sha256"] and orig["reference"]==r["reference_sha256"]
            ts = [template(e,p,im,q["prompt"],not i) for q in r["questions"]]
            assert orig["template"]==[t["template"] for t in ts]
            arms = {}
            for k,(v,ix) in variants(p["visual"],n["visual"],z,design).items():
                assert len(ix)==SIZES.get(k,49)
                content = tensor_hash(v)
                selected = ix.tolist()
                if k in BASE:
                    original = orig["arms"][k]
                    assert content==original["content"] and selected==original["selected"]
                    if not i:
                        assert original["answers"]==rd.run(p,ts,v,ix,k)
                    continue
                ans = rd.run(p,ts,v,ix,k,(0,len(ts)-1) if not i else ())
                arms[k] = dict(content=content,selected=selected,answers=ans)
            print(json.dumps(dict(id=r["id"],image=r["sha256"],reference=r["reference_sha256"],arms=arms),
                             allow_nan=False,separators=(",",":")),file=f,flush=True)
            if not i%4:
                print(i+1,len(jobs),rd.calls,round(time.monotonic()-start,1))
    assert rd.calls==len(jobs)*len(SIZES)+len(BASE)
    save("summary.json",dict(inputs=ids,base=old,panel=ids[0],model=model,n=len(jobs),source=source,
         tokens=rd.ids,cap=8,checks=rd.checks,calls=rd.calls,sizes=SIZES,basechecks=BASE,
         peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
