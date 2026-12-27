"""MS01. Keep 98 rows and their coordinates fixed while exchanging within-block differences."""
import json
import sys
import time

import torch

from common import OUT,expired,save
from contrast.language import Sharded
from engine import tensor_hash
from multitask.panel import panel
from multitask.read import prepare,selectors
from multitask.vqa import Answer,template
from revisitqa.anchor import paired
from scorecard import parents,read


def assignment(d):
    # Adjacent pairs in a stable sort by magnitude; rotate the last odd triplet.
    norms = d.norm(dim=1)
    order = torch.argsort(norms,stable=True)
    idx = torch.empty_like(order)
    idx[order[:-3]] = order[:-3].reshape(-1,2).flip(1).flatten()
    idx[order[-3:]] = order[-3:].roll(1)
    assert len(idx.unique())==len(d) and not torch.eq(idx,torch.arange(len(d),device=d.device)).any()
    return idx


def decompose(v,z):
    _,t,grid,_,_ = selectors(z)
    orient = (grid//28+grid%14//2)%2==1
    parts = torch.where(orient[:,None],t[:,[0,2,1,3]],t).reshape(49,2,2)
    pos,order = parts[:,:,0].flatten().sort()
    original = v[parts].float().mean(2).half()
    a,b = original.double().unbind(1)
    center = (a+b)/2
    half = (a-b)/2
    perm = assignment(half)
    def inject(x):
        w = torch.stack([center+x,center-x],1)
        assert torch.equal(w.mean(1),center)
        return w.half().flatten(0,1)[order]
    native = inject(half)
    merged = v[t].float().mean(1).half()
    assert torch.equal(native,original.flatten(0,1)[order])
    _,official,anchors = next(paired(v,z))
    assert torch.equal(native,official) and torch.equal(anchors,pos)
    shift = float((center-merged.double()).norm()/center.norm())
    out = dict(mean=(merged,grid),mean2=(native,pos),
               repeated=(merged.repeat_interleave(2,0)[order],pos),
               centered=(inject(torch.zeros_like(half)),pos),
               reversed=(inject(-half),pos),misplaced=(inject(half[perm]),pos))
    out["same_coords"] = (out["repeated"][0],grid.repeat_interleave(2)[order])
    data = dict(permutation=perm.tolist(),center_error=shift,rms=float(half.square().mean().sqrt()),
                energy=float(half.norm()/center.norm()),
                amp_diff=float((half.norm(dim=1)-half[perm].norm(dim=1)).norm()/half.norm()),
                max_center_drift=float((out["misplaced"][0][order.argsort()].double().reshape(49,2,-1).mean(1)-center).abs().max()))
    return out,data


@torch.inference_mode()
def main():
    model,part,src = sys.argv[1:]
    assert model=="7B"
    e = Sharded(read(parents()[1])["source"])
    rd = Answer(e)
    jobs = panel(parents()[0],part,src)
    begin = time.monotonic()
    n = 0
    with (OUT/"contrast.jsonl").open("x") as f:
        for i,r in enumerate(jobs):
            expired()
            im,p,ref,z = prepare(e,r)
            ts = [template(e,p,im,q["prompt"],i==0) for q in r["questions"]]
            arms,stats = decompose(p["visual"],z)
            row = dict(id=r["id"],questions=[q["id"] for q in r["questions"]],image=r["sha256"],
                       visual=tensor_hash(p["visual"]),template=[t["template"] for t in ts],
                       stats=stats,arms={})
            for name,(u,ix) in arms.items():
                result = rd.run(p,ts,u,ix,name,(0,) if not i else ())
                row["arms"][name] = dict(content=tensor_hash(u),selected=ix.tolist(),answers=result)
            print(json.dumps(row,separators=(",",":"),allow_nan=False),file=f,flush=True)
            n+=len(ts)
            if not i%5:
                print(i+1,len(jobs),n,round(time.monotonic()-begin,2))
    save("summary.json",dict(inputs=parents(),model=model,panel=parents()[0],part=part,src=src,
                             n=len(jobs),questions=n,checks=rd.checks,arms=list(arms),cap=8,
                             tokens=rd.ids,side=392,reference=parents()[2],
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
