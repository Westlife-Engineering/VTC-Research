"""PY01. Hold the top of the frame fixed while changing a visible length gauge."""
import json
import time

import torch
from PIL import Image
from attentionqa.mass import representation
from common import OUT, expired, parent_file, read_jsonl, save, sha
from engine import tensor_hash
from fruitqa.read import setup, templates, infer, LIMIT
from gaugeqa.panel import SIDE, group, span
from multitask.panel import rgb
from multitask.precision import recover
from scorecard import parents, read

WORDS = ("Yes","No")
ARMS = ("full","mean")
MODES = ("photo","blue")


def prompt(mode):
    name = {"photo":"defect in the industrial photo", "blue":"blue bar"}[mode]
    return [f"Is the horizontal span of the {name} {comp} than the red bar at the bottom? "
            "Compare left-to-right widths only. Answer Yes or No only." for comp in ("longer","shorter")]


def cells(run):
    gs = read_jsonl(parent_file(run,"panel.jsonl"))
    assert len(gs)==len({g["uid"] for g in gs})==read(run)["n"]==15
    assert len({r["id"] for g in gs for r in g["items"]})==3*len(gs)
    for g in gs:
        assert g==group(g["items"],g["turn"])
        for i,r in enumerate(g["items"]):
            for j,b in enumerate(g["bars"]):
                for mode in MODES:
                    yield dict(uid=g["uid"],id=r["id"],mode=mode,i=i,j=j,bar=b,turn=g["turn"],
                               larger=g["sizes"][i]>b),r


def frame(r,turn,bar,mode):
    im = Image.new("RGB",(392,392),"white")
    if mode=="photo":
        top = rgb(r).resize((SIDE,SIDE),Image.Resampling.BICUBIC)
        if turn:
            top = top.transpose(Image.Transpose.ROTATE_270)
        im.paste(top,(28,0))
    else:
        assert mode=="blue"
        l,t,x,y = r["bounds"]
        cx = (l+x)/2/r["width"]
        cy = (t+y)/2/r["height"]
        if turn:
            cx,cy = 1-cy,cx
        w = int(span(r,turn)+.5)
        left = round(28+SIDE*cx-w/2)
        top = max(0,min(SIDE-14,round(SIDE*cy)-7))
        im.paste((0,60,255),(left,top,left+w,top+14))
    left = (392-bar)//2
    im.paste((230,0,0),(left,357,left+bar,371))
    return im


@torch.inference_mode()
def main():
    ids = parents()
    e,rd = setup("7B",ids,WORDS)
    start = time.monotonic()
    with (OUT/"read.jsonl").open("x") as f:
        for k,(cell,r) in enumerate(cells(ids[0])):
            expired()
            im = frame(r,cell["turn"],cell["bar"],cell["mode"])
            qs = prompt(cell["mode"])
            p = e.prepare(im,392,taps=(16,),prompt=qs[0])
            p["repair"] = recover(e,p)
            ts = templates(e,p,im,qs,True,WORDS,k<2)
            assert torch.equal(ts[0]["ids"],p["ids"]) and torch.equal(ts[0]["pos"],p["pos"])
            row = dict(cell=cell,rgb=sha(im.tobytes()),repair=p["repair"],pixels=tensor_hash(p["pixels"]),arms={})
            for arm in ARMS:
                v,ix = representation(p["visual"],arm)
                row["arms"][arm] = infer(rd,p,ts,v,ix,arm,k<2)
            print(json.dumps(row,allow_nan=False,separators=(",",":")),file=f,flush=True)
            if k%12==1:
                print(k+1,rd.calls,round(time.monotonic()-start,2))
    save("summary.json",dict(inputs=ids,panel=ids[0],model="7B",calls=rd.calls,tokens=rd.ids,
         prompts={mode:prompt(mode) for mode in MODES},words=WORDS,methods=ARMS,cap=LIMIT,checks=rd.checks,
         device_map=e.model.hf_device_map,peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
