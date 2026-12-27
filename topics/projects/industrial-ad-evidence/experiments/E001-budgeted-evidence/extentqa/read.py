"""PG01. Larger vs smaller and orthogonal spatial questions in real defect photographs."""
from collections import Counter
import json
import sys
import time

import torch
from PIL import Image

from common import OUT, expired, parent_file, read_jsonl, save
from contrast.language import Sharded
from engine import Engine, tensor_hash
from multitask.panel import rgb
from multitask.precision import recover
from multitask.vqa import Answer
from pairingqa.run_pair import render, compress, decode, check
from scorecard import read, parents
from viewchoice.read import METHODS, ORDERS, variants

BASE = ("full","mean","copy0","copy1")
ARMS = {"real":BASE,"coordinates":BASE+("same0","same1")}
POLICY = {**METHODS,"same0":METHODS["copy0"],"same1":METHODS["copy1"]}
POS = {"x":("left","right"), "y":("top","bottom")}


def panel(rid,part):
    assert part in ("pilot","rest","next")
    rows = read_jsonl(parent_file(rid,"pairs.jsonl"))
    assert len(rows)==len({r["uid"] for r in rows})==read(rid)["n"]==95
    if part=="next":
        seen, output = Counter(), []
        for d in rows:
            if d["part"]=="rest":
                seen[d["category"]]+=1
                if seen[d["category"]]<=3:
                    output.append(d)
        return output
    data = [d for d in rows if d["part"]==part]
    assert len(data)==read(rid)["parts"][part]
    return data


def turns(ims,q,reverse):
    labels = ("First image","Second image")[::-1 if reverse else 1]
    if q in ("larger","smaller"):
        ask = f"In which image does the defect cover a {q} area of the photograph?"
    else:
        ask = f"In which image is the center of the defect closer to the {q} edge of the photograph?"
    text = ("\nThese are two samples of the same product with the same type of defect. "+ask+
            f"\nA. {labels[0]}\nB. {labels[1]}\nAnswer with the letter A or B only.")
    items = []
    for i,im in enumerate(ims):
        items.extend([dict(type="text",text=("First","Second")[i]+" image: "),dict(type="image",image=im)])
    return [dict(role="user",content=items+[dict(type="text",text=text)])]


def remap(t,b,sc,replica):
    # The same physical rows and order, but exact repetitions of the 49 mean anchors.
    pos = b["pos"].clone()
    for i,p in enumerate(sc):
        v,g = p["use"]
        if len(g)!=98:
            continue
        m,h = p["choices"]["mean"]
        bins = (g//28)*7+(g%14)//2
        assert torch.equal(v,m[bins])
        slots = torch.searchsorted(b["keep"],t["ix"][i,g])
        pos[:,:,slots] = t["pos"][:,:,t["ix"][i,h[bins]]]
    assert not torch.equal(pos,b["pos"])
    assert replica==tensor_hash(b["bare"])
    return dict(b,pos=pos)


def encode(e,r):
    im = rgb(r)
    im = im.resize((392,392),Image.Resampling.BICUBIC)
    p = e.prepare(im,392,taps=(16,))
    repair = recover(e,p)
    choices = variants(p["visual"])
    hashes = {k:dict(content=tensor_hash(z),positions=tensor_hash(ix),n=len(ix)) for k,(z,ix) in choices.items()}
    return dict(p,im=im,choices=choices),dict(id=r["id"],hashes=hashes,repair=repair)


def run(e,rd,d,mode,verify):
    images,info = zip(*(encode(e,r) for r in d["items"]),strict=True)
    scenes = [images[::-1 if i else 1] for i,j in ORDERS]
    answers, tests = {}, []
    for q in ("larger","smaller",*POS[d["axis"]]):
        ts = [render(e,sc,q,bool(j),make_turns=turns) for sc,(i,j) in zip(scenes,ORDERS,strict=True)]
        assert all(torch.equal(ts[i]["ids"],ts[i+2]["ids"]) for i in range(2))
        outputs,replicas = {},{}
        for arm in ARMS[mode]:
            for p,v in zip(images,POLICY[arm],strict=True):
                p["use"] = p["choices"][v]
            batch = [compress(t,sc,"use") for t,sc in zip(ts,scenes,strict=True)]
            if arm.startswith("copy"):
                replicas[arm[-1]] = [tensor_hash(b["bare"]) for b in batch]
            if arm.startswith("same"):
                batch = [remap(t,b,sc,digest) for t,b,sc,digest in
                         zip(ts,batch,scenes,replicas[arm[-1]],strict=True)]
            n = sum(len(p["use"][1]) for p in images)
            assert all(b["text"]==n+t["text"] for b,t in zip(batch,ts,strict=True))
            y = decode(rd,batch)
            if verify and q=="larger":
                test = check(e,rd,ts[0],batch[0],y[0],arm=="full" and not any(x["repair"] for x in info))
                assert test["err"]<.2
                tests.append(dict(arm=arm,**test))
            outputs[arm] = dict(n=n,y=y,positions=[tensor_hash(b["pos"]) for b in batch])
        answers[q] = dict(arms=outputs,templates=[t["text_hash"] for t in ts])
    return dict(uid=d["uid"],answers=answers,info=info,tests=tests)


@torch.inference_mode()
def main():
    model,mode,part = sys.argv[1:]
    assert model in ("3B","7B")
    ids = parents()
    rows = panel(ids[0],part)
    e = Engine() if model=="3B" else Sharded(read(ids[1])["source"])
    rd = Answer(e)
    begin = time.monotonic()
    with (OUT/"readings.jsonl").open("x") as f:
        for i,d in enumerate(rows):
            expired()
            z = run(e,rd,d,mode,i==0)
            print(json.dumps(z,allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(i+1,len(rows),rd.calls,round(time.monotonic()-begin,1))
    save("summary.json",dict(inputs=ids,model=model,mode=mode,part=part,arms=ARMS[mode],tokens=rd.ids,
                             n=len(rows),cap=8,orders=ORDERS,calls=rd.calls,side=392,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))

if __name__=="__main__":
    main()
