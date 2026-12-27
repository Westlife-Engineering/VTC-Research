"""PI01. Compare one-sided visual budgets, with and without attention-mass changes."""
import json
import sys
import time
import torch
from common import OUT,expired,parent_file,read_jsonl,save
from contrast.language import Sharded
from engine import Engine,tensor_hash
from extentqa.read import POS,ORDERS,panel,encode,turns
from extentmass.design import ARMS,pack,weighted
from pairingqa.run_pair import render,decode
from multitask.vqa import Answer
from scorecard import parents,read


def probe(e,rd,d,ref,check):
    imgs,info = zip(*(encode(e,q) for q in d["items"]),strict=True)
    assert tuple(ref["info"])==info and ref["uid"]==d["uid"]
    scenes = [imgs[::-1 if i else 1] for i,j in ORDERS]
    readings = {}
    for q in ("larger","smaller",*POS[d["axis"]]):
        expired()
        old = ref["answers"][q]
        ts = [render(e,sc,q,bool(j),make_turns=turns) for sc,(i,j) in zip(scenes,ORDERS,strict=True)]
        assert [t["text_hash"] for t in ts]==old["templates"]
        obs,cache = {},{}
        for arm in ARMS:
            k,side = (arm[:-1],int(arm[-1])) if arm!="mean" else ("mean",0)
            layout = ("twin" if k in ("twin","cancel") else "split" if k in ("split","balance") else "mean")
            if (layout,side) not in cache:
                batch = [pack(t,sc,i^side,k) for t,sc,(i,j) in zip(ts,scenes,ORDERS,strict=True)]
                cache[layout,side] = batch
            batch = cache[layout,side]
            rows = {"mean":98,"twin":147,"split":147}[layout]
            assert all(t["text"]+rows==b["text"] for t,b in zip(ts,batch,strict=True))
            pos = [tensor_hash(b["pos"]) for b in batch]
            if layout=="mean":
                assert pos==old["arms"]["mean"]["positions"]
            if layout=="split":
                assert pos==old["arms"]["copy"+str(side)]["positions"]
            if k=="mean":
                assert decode(rd,batch)==old["arms"]["mean"]["y"]
            with weighted(e,batch,k) as calls:
                y = decode(rd,batch)
            assert len(calls)==max(len(a["tokens"]) for a in y)
            obs[arm] = dict(n=rows,y=y,pos=pos)
        for (x,s),batch in cache.items():
            if s and x=="mean":
                assert all(torch.equal(b1["bare"],b2["bare"]) for b1,b2 in zip(batch,cache[x,0],strict=True))
        if check:
            assert decode(rd,cache["mean",0])==old["arms"]["mean"]["y"]
        readings[q] = dict(templates=old["templates"],arms=obs)
    return dict(uid=d["uid"],info=info,answers=readings)


@torch.inference_mode()
def main():
    model,fragment = sys.argv[1:]
    ids = parents()
    assert model in ("3B","7B")
    base = ids[1+int(model=="7B")]
    h = read(base)
    assert h["inputs"][0]==ids[0] and h["part"]=="next" and h["mode"]=="coordinates" and h["model"]==model
    r,m = map(int,fragment.split("/"))
    assert 0<=r<m
    data = panel(ids[0],"next")
    src = read_jsonl(parent_file(base,"readings.jsonl"))
    assert len(data)==len(src)==18
    e = Engine() if model=="3B" else Sharded(read(ids[1])["source"])
    rd = Answer(e)
    assert h["tokens"]==rd.ids
    start = time.monotonic()
    with (OUT/"readings.jsonl").open("x") as f:
        for i,(d,ref) in enumerate(zip(data[r::m],src[r::m],strict=True)):
            expired()
            record = probe(e,rd,d,ref,i==0)
            print(json.dumps(record,separators=(",",":"),allow_nan=False),file=f,flush=True)
            print(i+1,len(data[r::m]),rd.calls,round(time.monotonic()-start,2),flush=True)
    assert rd.calls==4*((len(ARMS)+1)*len(data[r::m])+1)
    save("summary.json",dict(inputs=ids,base=base,model=model,fragment=fragment,tokens=rd.ids,
                   orders=ORDERS,n=len(data[r::m]),calls=rd.calls,arms=ARMS,restored=True,
                   peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
