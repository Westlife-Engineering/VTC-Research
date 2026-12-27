"""OM02. Center a task-specified reference at three different stages of a fixed-width visual pipeline."""
import json
import sys
import time

from PIL import Image
import numpy as np
import torch

from amend.panel import SETS,queries
from attentionqa.mass import representation
from batchcode.recheck import make
from common import OUT,expired,save,parent_file,read_jsonl
from engine import tensor_hash
from fruitqa.read import setup
from gauge.inner import ALL
from gauge.read import LIMIT,questions
from multitask.panel import rgb
from multitask.precision import recover
from scorecard import parents,read

MODES = ("coordinate","pool","pool_source","pixel")
MID = ALL.index(50)


def mapping(grid,line,inverse=False):
    """Piecewise linear, strictly increasing, fix boundaries, map the guide to the middle."""
    a,b = (0.5,line/100.) if inverse else (line/100.,0.5)
    return np.interp(grid,[0.,a,1.],[0.,b,1.])


def weights(line):
    # Each new bin is a uniform average over original area; the two axes are separable.
    edges = mapping(np.arange(8)/7.,line,True)*14.
    lo = np.arange(14)
    overlap = np.maximum(0,np.minimum(edges[1:,None],lo+1)-np.maximum(edges[:-1,None],lo))
    lengths = np.diff(edges)
    assert np.allclose(overlap.sum(0),1.) and np.allclose(overlap.sum(1),lengths)
    return overlap/lengths[:,None]


def addresses(axis,line,inverse=False):
    # The original mean uses the first of two constituent rows. Preserve its offset from the cell center.
    y,x = np.indices((7,7))*2
    centers = (np.arange(7)+.5)/7
    loc = np.clip(np.rint(14*mapping(centers,line,inverse)-1),0,13).astype(int)
    if axis=="x":
        x[:] = loc
    else:
        assert axis=="y"
        y[:] = loc[:,None]
    return (y*14+x).reshape(-1)


def kernels(axis,line):
    uniform = weights(50)
    w = weights(line)
    return np.kron(uniform,w) if axis=="x" else np.kron(w,uniform)


def rescale(im,axis,line):
    """A fixed 392-square canvas, no guide or defect marks inserted."""
    assert im.size==(392,392) and im.mode=="RGB" and axis in ("x","y")
    if line==50:
        return im
    k = 392*line/100.
    horizontal = axis=="x"
    wh = (196,392) if horizontal else (392,196)
    one = (0,0,k,392) if horizontal else (0,0,392,k)
    other = (k,0,392,392) if horizontal else (0,k,392,392)
    pic = Image.new("RGB",im.size)
    pic.paste(im.resize(wh,Image.Resampling.BICUBIC,box=one),(0,0))
    pic.paste(im.resize(wh,Image.Resampling.BICUBIC,box=other),(196,0) if horizontal else (0,196))
    return pic


def capture(e,im):
    p = e.prepare(im,392,taps=(16,))
    p["repair"] = recover(e,p)
    return p


def compute(e,rd,im,c,check=False):
    im = im.resize((392,392),Image.Resampling.BICUBIC)
    axis = SETS[c][0]
    p = capture(e,im)
    q = questions(c)["middle"]
    t = make(e,p,q,True,im if check else None)
    base,ix = representation(p["visual"],"mean")
    assert torch.equal(ix,torch.tensor(addresses(axis,50),device=e.device))
    batches = {k:[] for k in MODES}
    meta = []
    for line in ALL:
        expired()
        forward,back = [torch.tensor(addresses(axis,line,a),device=e.device) for a in (False,True)]
        kernel = torch.tensor(kernels(axis,line),device=e.device,dtype=torch.float32)
        moved = (kernel@p["visual"].float()).to(base.dtype)
        if line==50:
            # Compare accumulation paths before using exactly the original pooled tensor at the identity.
            err = (moved.float()-base.float()).abs()
            assert float(err.max())<=.03125
            moved = base
            a = p
            pixels = base
        else:
            a = capture(e,rescale(im,axis,line))
            pixels,_ = representation(a["visual"],"mean")
        batches["coordinate"].append((base,forward))
        batches["pool"].append((moved,ix))
        batches["pool_source"].append((moved,back))
        batches["pixel"].append((pixels,ix))
        meta.append(dict(line=line,source=tensor_hash(moved),pixel=tensor_hash(pixels),
                         raw=tensor_hash(a["pixels"]),repair=a["repair"]))
    out = {}
    for method,pairs in batches.items():
        v,j = [torch.stack(x) for x in zip(*pairs,strict=True)]
        assert torch.equal(v[MID],base) and torch.equal(j[MID],ix)
        res = rd.run(p,[t]*len(pairs),v,j,method,(0,MID,4) if check else (),LIMIT)
        out[method] = [dict(tokens=z["tokens"],raw=z["raw"],stop=z["stop"]) for z in res]
    assert all(z[MID]==out["pool"][MID] for z in out.values())
    return dict(arms=out,template=t["template"],meta=meta,mean=tensor_hash(base),
                native=tensor_hash(p["visual"]),kernel_error=float(err.max()))


@torch.inference_mode()
def main():
    m,part = sys.argv[1:]
    ids = parents()
    e,rd = setup(m,ids,("A","B"))
    prior = ids[2 if m=="7B" else 1]
    h = read(prior)
    assert h["part"]==part and h["inputs"][0]==ids[0] and h["model"]==m and h["cap"]==LIMIT
    jobs = [x for x in queries(ids[0]) if list(SETS).index(x["category"])%2==int(part)]
    prev = read_jsonl(parent_file(prior,"guide.jsonl"))
    originals = read_jsonl(parent_file(h["base"],"edits.jsonl"))
    ctrl = {}
    begin = time.monotonic()
    with (OUT/"recenter.jsonl").open("x") as f:
        for i,(r,b,old) in enumerate(zip(jobs,prev,originals,strict=True)):
            expired()
            c = r["category"]
            assert b["ticket"]==r["ticket"]==old["ticket"] and b["digest"]==r["sha256"]
            a = compute(e,rd,rgb(r),c,not i)
            assert a["template"]==b["templates"]["middle"] and a["native"]==old["arms"]["full"]["content"]
            assert a["mean"]==old["arms"]["mean"]["content"]
            print(json.dumps(dict(ticket=r["ticket"],digest=r["sha256"],**a),separators=(",",":"),
                             ensure_ascii=False,allow_nan=False),file=f,flush=True)
            if c not in ctrl:
                y = min((u for u in jobs if u["category"]==c),key=lambda u:u["reference_sha256"])
                control = compute(e,rd,rgb(y,True),c)
                ctrl[c] = dict(digest=y["reference_sha256"],**control)
            print(i+1,len(jobs),rd.calls,round(time.monotonic()-begin,2))
    assert rd.calls==156 and len(ctrl)==3 and len(jobs)==36
    save("fixed.json",ctrl)
    save("summary.json",dict(inputs=ids,prior=prior,part=part,model=m,lines=ALL,cap=LIMIT,arms=MODES,n=len(jobs),
              calls=rd.calls,checks=rd.checks,peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
