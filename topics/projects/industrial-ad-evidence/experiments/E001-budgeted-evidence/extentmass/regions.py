"""PI02. Causal locations of one-sided preference, with identical-image placebos."""
import json
import sys
import time

import torch
from common import OUT,expired,parent_file,read_jsonl,save
from contrast.language import Sharded
from engine import Engine,tensor_hash
from extentmass.design import pack,weighted
from extentqa.read import panel,ORDERS,turns,encode
from multitask.vqa import Answer
from pairingqa.run_pair import decode,render
from scorecard import parents,read

WINDOWS = ("prefix","own","other","separator","read","boost")
ARMS = ("mean",)+tuple(a+str(j) for a in WINDOWS for j in (0,1))
PROMPTS = ("larger","smaller")


def question(e,rd,imgs,prior,q,mode):
    # Placebo batch = XX options AB / BA and YY options AB / BA.
    # Its '0' intervention always acts on displayed image one. In 'pair', it follows X.
    x = mode=="pair"
    scenes = [imgs[::-1 if i else 1] if x else (imgs[i],imgs[i]) for i,j in ORDERS]
    ts = [render(e,sc,q,bool(j),make_turns=turns) for sc,(i,j) in zip(scenes,ORDERS,strict=True)]
    assert [t["text_hash"] for t in ts]==prior["templates"]
    cache = [[pack(t,sc,(i if x else 0)^side,"mean") for t,sc,(i,j) in zip(ts,scenes,ORDERS,strict=True)]
                  for side in (0,1)]
    for a,b in zip(*cache,strict=True):
        assert torch.equal(a["pos"],b["pos"]) and torch.equal(a["bare"],b["bare"])
        assert torch.equal(a["visual"],(a["groups"]>=0)|(b["groups"]>=0))
        if not x:
            assert torch.equal(a["bare"][0,a["groups"]>=0],a["bare"][0,b["groups"]>=0])
    assert [tensor_hash(u["pos"]) for u in cache[0]]==prior["arms"]["mean"]["pos"]
    result = {}
    for arm in ARMS:
        k,side = (arm[:-1],int(arm[-1])) if arm!="mean" else ("mean",0)
        with weighted(e,cache[side],k) as calls:
            y = decode(rd,cache[side])
        assert len(calls)==max(len(a["tokens"]) for a in y)
        if x and arm in prior["arms"]:
            assert y==prior["arms"][arm]["y"]
        result[arm] = y
    return result


@torch.inference_mode()
def main():
    model,fragment = sys.argv[1:]
    ids = parents()
    k = 1+int(model=="7B")
    assert model in ("3B","7B")
    i,m = map(int,fragment.split("/"))
    assert 0<=i<m
    data = panel(ids[0],"next")
    prior = {}
    for key in ids[k:k+2]:
        h = read(key)
        assert h["model"]==model and h["inputs"][0]==ids[0]
        prior.update({r["uid"]:r for r in read_jsonl(parent_file(key,"readings.jsonl"))})
    assert len(data)==len(prior)==18
    e = Engine() if model=="3B" else Sharded(read(ids[1])["source"])
    rd = Answer(e)
    assert rd.ids==h["tokens"]
    start = time.monotonic()
    with (OUT/"areas.jsonl").open("x") as file:
        for j,d in enumerate(data[i::m]):
            expired()
            ref = prior[d["uid"]]
            imgs,info = zip(*(encode(e,r) for r in d["items"]),strict=True)
            assert tuple(ref["info"])==info
            out = dict(uid=d["uid"])
            for mode in ("pair","placebo"):
                out[mode] = {q:question(e,rd,imgs,ref["answers"][q],q,mode) for q in PROMPTS}
            print(json.dumps(out,allow_nan=False,separators=(",",":")),file=file,flush=True)
            print(j+1,len(data[i::m]),rd.calls,round(time.monotonic()-start,2),flush=True)
    assert rd.calls==4*len(data[i::m])*len(ARMS)
    save("summary.json",dict(inputs=ids,model=model,tokens=rd.ids,fragment=fragment,n=len(data[i::m]),
         prior_equal=True,calls=rd.calls,arms=ARMS,peak=[torch.cuda.max_memory_allocated(u)
         for u in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
