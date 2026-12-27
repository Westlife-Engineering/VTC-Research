"""NX01. Exchange real high-resolution details between donors with different correct answers."""
from itertools import product
import json
import sys
import time

import torch
from PIL import Image

from common import OUT,expired,save,parent_file,read_jsonl
from contrast.language import Sharded
from engine import Engine,tensor_hash
from identical.freeze import restore
from multitask.panel import rgb
from multitask.precision import recover
from multitask.release import BOX,load
from multitask.vqa import Answer,template
from reallocateqa.measure import pooling
from reallocateqa.plan import pieces,plan
from scorecard import parents,read

REGIONS = ("hot","cold")
CODES = tuple(a+b+c for a,b,c in product("AB","AB","AB0"))


def codes(x,y,layout,region):
    """Code positions: 33 other rows, 4 local means, 16 centered residuals (or 0)."""
    assert x.shape==y.shape and x.shape[0]==196
    spans = pieces(layout,region)
    detail,center,mu,residual = {},{},{},{}
    for k,v in zip("AB",(x,y),strict=True):
        (detail[k],center[k]),ids,area = pooling(v,spans)
        mask = area==1
        members = torch.tensor([orig for (own,orig) in spans if len(own)==1],device=x.device)
        assert members.shape==(16,4)
        mu[k] = v[members].float().mean(1)
        residual[k] = detail[k][mask].float()-mu[k]
        assert torch.equal(center[k][mask],mu[k].half())
    result = {}
    for code in CODES:
        a,b,c = code
        rows = center[a].clone()
        if c=="0":
            rows[mask] = center[b][mask]
        elif b==c:
            rows[mask] = detail[b][mask]
        else:
            rows[mask] = (mu[b]+residual[c]).half()
        assert torch.isfinite(rows).all()
        result[code] = rows
    assert torch.equal(result["AAA"],detail["A"]) and torch.equal(result["BBB"],detail["B"])
    assert torch.equal(result["AA0"],center["A"]) and torch.equal(result["BB0"],center["B"])
    return result,ids,area


def prep(e,row,d,check,old):
    im = rgb(row).resize((392,392),Image.Resampling.BICUBIC)
    p = e.prepare(im,392,taps=(16,))
    fix = recover(e,p)
    ts = [template(e,p,im,v["prompt"],check) for v in d["views"]]
    assert old["image"]==row["sha256"] and old["repair"]==fix
    assert old["visual"]==tensor_hash(p["visual"]) and old["template"]==[t["template"] for t in ts]
    return p,ts


def run_case(e,rd,d,rows,base,check):
    layout = base["design"]
    (p,ts),(q,us) = [prep(e,r,d,check,ref) for r,ref in zip(rows,base["cases"],strict=True)]
    for a,b in zip(ts,us,strict=True):
        assert all(torch.equal(a[k],b[k]) for k in ("before","after","ids","pos"))
    obs = {}
    for region in REGIONS:
        data,indices,area = codes(p["visual"],q["visual"],layout,region)
        out = {}
        for code,z in data.items():
            a,b,c = code
            source = tensor_hash(z)
            endpoint = (a==b and c in (a,"0"))
            if endpoint:
                method = "detail" if c==a else "repeat"
                orig = base["cases"]["AB".index(a)]["arms"][region+"."+method+".raw"]
                assert source==orig["content"] and orig["selected"]==indices.tolist() and orig["area"]==area.tolist()
                values = orig["answers"]
                if check:
                    assert values==rd.run(p,ts,z,indices,code)
            else:
                values = rd.run(p,ts,z,indices,code)
            out[code] = dict(content=source,answers=values,replayed=endpoint and check,source_endpoint=endpoint)
        obs[region] = out
    return dict(uid=d["uid"],layout=layout,images=d["digests"],cells=obs)


@torch.inference_mode()
def main():
    model,part = sys.argv[1:]
    ids = parents()
    original = ids[1 if model=="3B" else 2]
    meta = read(original)
    assert meta["frozen"]==ids[0] and meta["part"]==part and meta["model"]==model
    jobs = [(d,rows) for d,rows in restore(ids[0],part) if d["task"] in meta["task"].split(",")]
    old = read_jsonl(parent_file(original,"density.jsonl"))
    assert len(old)==len(jobs)==meta["n"]
    boxes = load("mmad_bbox.json",BOX)
    e = Engine() if model=="3B" else Sharded(read(ids[1])["source"])
    rd = Answer(e)
    assert rd.ids==meta["tokens"]
    start = time.monotonic()
    with (OUT/"cases.jsonl").open("x") as f:
        for i,((d,rows),ref) in enumerate(zip(jobs,old,strict=True)):
            expired()
            assert d["uid"]==ref["uid"] and d["digests"]==[r["sha256"] for r in rows]
            assert all(r["status"]=="abnormal" for r in rows)
            assert ref["design"]==plan([boxes[r["id"]] for r in rows],d["uid"])
            output = run_case(e,rd,d,rows,ref,not i)
            print(json.dumps(output,allow_nan=False,separators=(",",":")),file=f,flush=True)
            if not i%4:
                print(i+1,len(jobs),rd.calls,round(time.monotonic()-start,1))
    assert rd.calls==16*len(jobs)+8
    save("summary.json",dict(inputs=ids,frozen=ids[0],original=original,n=len(jobs),model=model,
                             part=part,codes=CODES,regions=REGIONS,calls=rd.calls,tokens=rd.ids,cap=8,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
