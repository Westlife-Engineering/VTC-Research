"""NU03. Same visual encoder and text for matched images, change only the pooled rows."""
import json
import sys
import time

import torch
from PIL import Image

from attentionqa.mass import representation
from common import OUT,expired,save,parent_file,read_jsonl,sha
from contrast.language import Sharded
from engine import Engine,tensor_hash
from identical.freeze import restore
from learnmerge.evaluate import MODES,fitcheck,transform
from learnmerge.pooling import from_state
from multitask.panel import rgb
from multitask.precision import recover
from multitask.vqa import Answer,template
from scorecard import parents,read


def image(e,rd,row,views,base,nets,forbidden,first):
    im = rgb(row)
    assert row["sha256"]==base["image"] and row["sha256"] not in forbidden
    assert sha(im.tobytes()) not in forbidden
    im = im.resize((392,392),Image.Resampling.BICUBIC)
    p = e.prepare(im,392,taps=(16,))
    fix = recover(e,p)
    ts = [template(e,p,im,v["prompt"],first) for v in views]
    mark = dict(image=row["sha256"],visual=tensor_hash(p["visual"]),repair=fix,
             template=[t["template"] for t in ts],ids=[tensor_hash(t["ids"]) for t in ts],
             positions=[tensor_hash(t["pos"]) for t in ts])
    assert all(u==base[k] for k,u in mark.items())
    mark["arms"] = {}
    m,idx = representation(p["visual"],"mean")
    assert tensor_hash(m)==base["arms"]["mean"]["content"]
    if first:
        assert transform(e,rd,p,ts,m,idx,"mean",8)==base["arms"]["mean"]["answers"]
    for k in ("both",*MODES):
        v,ix = (m,idx) if k=="both" else nets[k](p["visual"])
        assert torch.equal(ix,idx) and torch.isfinite(v).all()
        ans = transform(e,rd,p,ts,v,ix,k.split(".")[0],8)
        mark["arms"][k] = dict(content=tensor_hash(v),selected=ix.tolist(),answers=ans)
    return mark


@torch.inference_mode()
def main():
    model,part = sys.argv[1:3]
    assert model in ("3B","7B")
    ids = parents()
    start = 1 if model=="3B" else 2
    orig = ids[start]
    train = ids[start+1:start+5]
    m = read(orig)
    assert m["frozen"]==ids[0] and m["model"]==model and m["part"]==part
    records = read_jsonl(parent_file(orig,"cases.jsonl"))
    jobs = restore(ids[0],part)
    weights,training = fitcheck(train)
    forbidden = {z[k] for z in training for k in ("file","pixels")}
    e = Engine() if model=="3B" else Sharded(read(ids[1])["source"])
    rd = Answer(e)
    assert m["tokens"]==rd.ids
    nets = {k:from_state(w,e.device) for k,w in weights.items()}
    t0 = time.monotonic()
    with (OUT/"cases.jsonl").open("x") as f:
        for j,((d,rows),base) in enumerate(zip(jobs,records,strict=True)):
            expired()
            assert d["uid"]==base["uid"]
            cases = [image(e,rd,r,d["views"],x,nets,forbidden,not j)
                     for r,x in zip(rows,base["cases"],strict=True)]
            assert len(cases)==2 and all(cases[0][k]==cases[1][k] for k in ("template","ids","positions"))
            print(json.dumps(dict(uid=d["uid"],cases=cases),separators=(",",":"),allow_nan=False),file=f,flush=True)
            if j%4==0:
                print(j+1,len(jobs),rd.calls,round(time.monotonic()-t0,1))
    assert rd.calls==2+10*len(jobs)
    save("summary.json",dict(inputs=ids,model=model,part=part,frozen=ids[0],base=orig,training=train,
                            tokens=rd.ids,arms=["both",*MODES],calls=rd.calls,n=len(jobs),overlap=0,
                            peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
