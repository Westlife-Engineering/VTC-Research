"""RF06. After a separate routing decision, spend the second read on one tile only."""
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
from referral.listen import CAP,view
from referral.panel import restore,questions,SIDE,TILE
from scorecard import parents,read


def tile_indices(side,device):
    return torch.arange(576,device=device).reshape(24,24)[6:18,side*12:(side+1)*12].flatten()


def directions(d):
    old=questions(d,0)["side0"]
    tail=old[old.index("Draw one tight box"):].replace(str(SIDE),str(TILE))
    return (f"One photograph of a defective {d['category']} is shown. "
            f"Locate the defect on the {TILE} by {TILE} pixel image. "+tail)


def reduced(rows):
    z=rows.float().reshape(2,6,2,6,2,-1).mean((2,4)).to(rows.dtype)
    y=z.repeat_interleave(2,dim=1).repeat_interleave(2,dim=2)
    sel=torch.arange(144,device=rows.device).reshape(12,12)[::2,::2].flatten()
    return z.reshape(2,36,-1),sel,y.reshape(2,144,-1)


def predict(e,rd,d,verify):
    ims=[rgb(x).resize((TILE,TILE),Image.Resampling.BICUBIC) for x in d["items"]]
    text=directions(d)
    crop=[e.prepare(im,TILE,taps=(16,),prompt=text) for im in ims]
    repairs=[recover(e,p) for p in crop]
    tt=[make(e,p,text,True) for p in crop]
    ind=torch.arange(144,device=e.device)
    assert all(torch.equal(t["ids"],p["ids"]) and torch.equal(t["pos"],p["pos"])
               for p,t in zip(crop,tt,strict=True))
    fresh=torch.stack([p["visual"] for p in crop])
    def decode(p,t,z,index,name,check):
        expired()
        items=rd.run(p,t,z,index,name,(0,) if check else (),CAP)
        return dict(content=[tensor_hash(u) for u in z],n=index.shape[-1],indices=tensor_hash(index),
             templates=[x["template"] for x in t],text=[x["text"] for x in t],
             answers=[dict(raw=y["raw"],tokens=y["tokens"],stop=y["stop"]) for y in items])
    clear=decode(crop[0],tt,fresh,ind,"full",verify and not repairs[0])
    layouts=[]
    for flip in (0,1):
        image=view(ims,flip)
        stmt=[questions(d,flip)["side"+str(j)] for j in (0,1)]
        base=e.prepare(image,SIDE,taps=(16,),prompt=stmt[0])
        repair=recover(e,base)
        ts=[make(e,base,prompt,True) for prompt in stmt]
        idx=torch.stack([tile_indices(i^flip,e.device) for i in (0,1)])
        assert idx.unique().numel()==288
        for j in (0,1):
            assert torch.equal(base["pixels"].view(576,4,-1)[idx[j]].flatten(0,1),crop[j]["pixels"])
        fine=base["visual"][idx]
        coarse,addr,repeat=reduced(fine)
        runs={"fresh":clear,
            "local":decode(crop[0],tt,fine,ind,"local",verify and not flip),
            "repeat":decode(crop[0],tt,repeat,ind,"repeat",verify and not flip),
            "coarse":decode(crop[0],tt,coarse,addr,"coarse",verify and not flip),
            "global":decode(base,ts,fine,idx,"global",verify and not flip)}
        layouts.append(dict(flip=flip,canvas=sha(image.tobytes()),full=tensor_hash(base["visual"]),
                            arms=runs,repair=repair))
    return dict(uid=d["uid"],layouts=layouts,crop_repairs=repairs)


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
    tic=time.monotonic()
    path=OUT/"detail.jsonl"
    with path.open("x") as f:
        for i,d in enumerate(rows):
            expired()
            item=predict(e,rd,d,i==0)
            print(json.dumps(item,allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(i+1,d["category"],round(time.monotonic()-tic,2),rd.calls,flush=True)
    assert len(rd.checks)==5 and rd.calls==9*len(rows)
    save("summary.json",dict(inputs=ids,part=part,shard=shard,n=len(rows),checks=rd.checks,
         cap=CAP,calls=rd.calls,digest=sha(path.read_bytes()),model=model,
         peak=[torch.cuda.max_memory_allocated(k) for k in range(2)]))


if __name__=="__main__":
    main()
