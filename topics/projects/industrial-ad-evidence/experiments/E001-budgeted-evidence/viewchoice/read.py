"""NM01. The visual budget should signal which side only when that information is intended."""
from itertools import product
from pathlib import Path
import json,os,sys,time

import torch
from PIL import Image

from attentionqa.mass import representation
from common import OUT,expired,parent_file,read_jsonl,save,sha
from contrast.language import Sharded
from engine import Engine,tensor_hash
from multitask.precision import recover
from multitask.vqa import Answer
from pairingqa.run_pair import check,compress,decode,render
from revisitqa.anchor import paired
from roles.data import load_rgb
from scorecard import parents,read

CAMERAS = ("C1","C2","C3","C4","C5")
ORDERS = tuple(product((0,1),repeat=2))
METHODS = {"full":("full","full"),"mean":("mean","mean"),"split":("split","split"),
           "copy":("copy","copy"),"split0":("split","mean"),"split1":("mean","split"),
           "copy0":("copy","mean"),"copy1":("mean","copy")}


def panel(rid,part):
    p = parent_file(rid,"cameras.jsonl")
    assert Path(os.environ["IED_MANIFEST"]).resolve()==p.resolve()
    data,h = read_jsonl(p),read(rid)
    assert len(data)==h["n"]==45 and h["digest"]==sha(p.read_bytes())
    assert part in ("pilot","rest","all")
    return [r for r in data if part=="all" or r["pilot"]==(part=="pilot")]


def turns(images,body,reverse):
    assert not body
    labels = ("First image","Second image")[::-1 if reverse else 1]
    q = ("\nThe two photographs show the same industrial item from different angles. "
         "Only one view shows a visible defect. Which view shows it?\n"
         f"A. {labels[0]}\nB. {labels[1]}\nAnswer with the letter A or B only.")
    items = []
    for k,im in enumerate(images):
        items.extend([dict(type="text",text=("First","Second")[k]+" image: "),dict(type="image",image=im)])
    return [dict(role="user",content=items+[dict(type="text",text=q)])]


def variants(v):
    full = representation(v,"full")
    mean,ix = representation(v,"mean")
    _,split,iy = next(paired(v,v.new_zeros(196)))
    bins = lambda i:(i//28)*7+(i%14)//2
    assert torch.equal(bins(ix),torch.arange(49,device=v.device))
    assert torch.equal(torch.bincount(bins(iy)),torch.full_like(ix,2))
    copy = mean[bins(iy)]
    return dict(full=full,mean=(mean,ix),split=(split,iy),copy=(copy,iy))


def image(e,r):
    im = load_rgb(r).resize((392,392),Image.Resampling.BICUBIC)
    p = e.prepare(im,392,taps=(16,))
    repair = recover(e,p)
    choices = variants(p["visual"])
    hashes = {k:dict(content=tensor_hash(z),positions=tensor_hash(ix),n=len(ix)) for k,(z,ix) in choices.items()}
    return dict(p,im=im,repair=repair,choices=choices),dict(id=r["id"],hashes=hashes,repair=repair)


def score_one(e,rd,rows,verify):
    views,info = zip(*(image(e,r) for r in rows),strict=True)
    scenes = [list(views)[::-1 if order else 1] for order,reverse in ORDERS]
    inputs = [render(e,p,"",bool(swap),make_turns=turns) for p,(order,swap) in zip(scenes,ORDERS,strict=True)]
    assert all(torch.equal(inputs[i]["ids"],inputs[i+2]["ids"]) for i in range(2))
    out,tests = {},[]
    for arm,policy in METHODS.items():
        for camera,p in enumerate(views):
            p["use"] = p["choices"][policy[camera]]
        batch = [compress(t,sc,"use") for t,sc in zip(inputs,scenes,strict=True)]
        n = sum(p["use"][0].shape[0] for p in views)
        assert all(b["text"]==n+t["text"] for b,t in zip(batch,inputs,strict=True))
        seq = decode(rd,batch)
        if verify:
            for j in (0,3):
                native = arm=="full" and not any(p["repair"] for p in views)
                z = check(e,rd,inputs[j],batch[j],seq[j],native)
                assert z["err"]<.2
                tests.append(dict(arm=arm,index=j,**z))
        out[arm] = dict(n=n,answers=seq,positions=[tensor_hash(b["pos"]) for b in batch])
    for k in ("","0","1"):
        assert out["copy"+k]["positions"]==out["split"+k]["positions"]
    return dict(info=info,templates=[t["text_hash"] for t in inputs],arms=out,tests=tests)


@torch.inference_mode()
def main():
    model,part = sys.argv[1:]
    assert model in ("3B","7B")
    ids = parents()
    rows = panel(ids[0],part)
    e = Engine() if model=="3B" else Sharded(read(ids[1])["source"])
    rd = Answer(e)
    begin = time.monotonic()
    with (OUT/"choices.jsonl").open("x") as f:
        for i,d in enumerate(rows):
            expired()
            outputs = [score_one(e,rd,rs,not i and not j) for j,rs in enumerate(d["views"])]
            assert outputs[0]["templates"]==outputs[1]["templates"]
            print(json.dumps(dict(uid=d["uid"],cases=outputs),separators=(",",":"),allow_nan=False),file=f,flush=True)
            print(i+1,len(rows),rd.calls,round(time.monotonic()-begin,1))
    save("summary.json",dict(inputs=ids,panel=ids[0],part=part,model=model,methods=METHODS,
                             n=len(rows),calls=rd.calls,cap=8,orders=ORDERS,tokens=rd.ids,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
