"""RF01. Transfer a free inspection phrase to a 7B detector-reader, not a class list."""
import json
import sys
import time

import torch
from PIL import Image
from batchcode.recheck import make
from common import OUT,expired,save,sha
from contrast.language import Sharded
from engine import tensor_hash
from multitask.panel import rgb
from multitask.precision import recover
from multitask.vqa import Answer
from referral.panel import restore,SIDE,TILE,questions,which,joint
from scorecard import read,parents


CAP=70
BLOCK=6


def view(ims,flip):
    assert len(ims)==2 and all(im.size==(TILE,TILE) for im in ims)
    sheet=Image.new("RGB",(SIDE,SIDE),(235,235,235))
    for j,im in enumerate(ims):
        sheet.paste(im,((j^flip)*TILE,TILE//2))
    return sheet


def reduce(z):
    a=SIDE//28
    assert len(z)==a*a and a%8==0
    pos=torch.arange(a*a,device=z.device).view(a,a)[::2,::2].flatten()
    x=z.float().reshape(a//2,2,a//2,2,-1).mean((1,3)).flatten(0,1)
    return x.to(z.dtype),pos


def infer(e,rd,scene,images,flip,verify,task="listened"):
    im=view(images,flip)
    locate=task=="listened"
    raw={"listened":questions,"which":which,"joint":joint}[task](scene,flip)
    queries=sorted(set(raw.values()),key=lambda x:sha(x.encode()))
    n=len(queries)
    assert 2<=n<=12
    p=e.prepare(im,SIDE,taps=(16,),prompt=queries[0])
    repair=recover(e,p)
    t=[make(e,p,q,True) for q in queries]
    assert torch.equal(t[0]["ids"],p["ids"]) and torch.equal(t[0]["pos"],p["pos"])
    assert p["n"]==576 and len({r["template"] for r in t})==n
    z=p["visual"]
    arms={}
    for name,(v,ix) in (("full",(z,torch.arange(len(z),device=z.device))),("mean",reduce(z))):
        items=[]
        for j in range(0,n,BLOCK):
            expired()
            check=(0,) if verify and not j and not repair else ()
            batch=t[j:j+BLOCK]
            a=rd.run(p,batch,v,ix,name,check,CAP if locate else 1)
            if locate:
                items.extend(dict(raw=y["raw"],tokens=y["tokens"],stop=y["stop"]) for y in a)
            else:
                items.extend(a)
        assert len(items)==n
        arms[name]=dict(n=len(ix),content=tensor_hash(v),indices=tensor_hash(ix),answers=items)
    return dict(flip=flip,canvas=sha(im.tobytes()),repair=repair,arms=arms,
        prompts=[sha(q.encode()) for q in queries],templates=[q["template"] for q in t],
        words=[q["text"] for q in t],route={k:queries.index(v) for k,v in raw.items()})


@torch.inference_mode()
def main():
    model,part,shard=sys.argv[1:4]
    assert model=="7B" and part in ("pilot","rest") and shard in ("all","0","1")
    ids=parents()
    rows=restore(ids[0],part)
    assert len(rows)==(16 if part=="pilot" else 32)
    if shard!="all":
        rows=rows[int(shard)::2]
    e=Sharded(read(ids[1])["source"])
    rd=Answer(e)
    assert sys.argv[4:] in ([],["which"],["joint"])
    locate=len(sys.argv)==4
    task="listened" if locate else sys.argv[4]
    if not locate:
        pair=[e.tokenizer.encode(x,add_special_tokens=False) for x in "LR"]
        assert list(map(len,pair))==[1,1]
        rd.ids=[s[0] for s in pair]
        rd.letter=torch.tensor(rd.ids,device=rd.head)
    tic=time.monotonic()
    path=OUT/(task+".jsonl")
    with path.open("x") as f:
        for i,d in enumerate(rows):
            expired()
            ims=[rgb(r).resize((TILE,TILE),Image.Resampling.BICUBIC) for r in d["items"]]
            parts=[infer(e,rd,d,ims,b,not rd.checks,task) for b in range(2)]
            assert parts[0]["prompts"]==parts[1]["prompts"] and parts[0]["templates"]==parts[1]["templates"]
            assert parts[0]["canvas"]!=parts[1]["canvas"]
            print(json.dumps(dict(uid=d["uid"],layouts=parts),allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(i+1,d["category"],round(time.monotonic()-tic,2),rd.calls,flush=True)
    assert len(rd.checks)==2
    save("summary.json",dict(inputs=ids,part=part,shard=shard,n=len(rows),checks=rd.checks,
         block=BLOCK,cap=CAP if locate else 1,labels=rd.ids,calls=rd.calls,digest=sha(path.read_bytes()),model=model,
         peak=[torch.cuda.max_memory_allocated(k) for k in range(2)]))


if __name__=="__main__":
    main()
