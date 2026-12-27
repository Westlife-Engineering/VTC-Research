"""NW01. Recompute the exact NR01 visual prefix and read out the unchanged NO questions."""
import json,time

import torch

from attentionqa.mass import representation
from common import OUT,expired,parent_file,read_jsonl,save
from engine import tensor_hash
from fruitqa.design import KEYS,WORDS,images,qa
from fruitqa.read import setup,templates,LIMIT
from kvbinding.core import transform,MODES,SOURCES
from kvreduce.core import answer,discrepancy
from locofields.data import load_rgb
from multitask.precision import recover
from prefixreuse.kvcore import prefill,fingerprint
from scorecard import parents,read


def evaluate(e,rd,p,ts,prior,cap=LIMIT):
    pre,={t["prefix"] for t in ts}
    for t in ts:
        assert t["n"]==p["n"]==196 and torch.equal(t["before"],ts[0]["before"])
        assert torch.equal(t["ids"][:,:pre+196],ts[0]["ids"][:,:pre+196])
        assert torch.equal(t["pos"][:,:,:pre+196],ts[0]["pos"][:,:,:pre+196])
    out,check,hashes={},{},{}
    for source in SOURCES:
        v,ix=representation(p["visual"],source)
        state=prefill(e,ts[0],v,ix)
        hashes[source]=fingerprint(state)
        assert hashes[source]==prior["details"][source]["prefix_hash"]
        for mode in MODES:
            expired()
            trial=transform(state,pre,source=="repeat",mode)
            out[source+"."+mode]=answer(rd,ts,trial,False,cap)
        assert hashes[source]==fingerprint(state)
        x={m:out[source+"."+m] for m in MODES}
        check[source+".nr"]=discrepancy(prior["answers"][source],x["intact"])
        check[source+".joint"]=discrepancy(x["intact"],x["joint"])
        check[source+".avg"]=discrepancy(x["k"],x["kv"])
    return dict(answers=out,checks=check,hashes=hashes)


@torch.inference_mode()
def main(evaluator=evaluate,sources=SOURCES,modes=MODES):
    ids=parents()
    raw,nr=ids[:2]
    h,g=read(raw),read(nr)
    assert h["model"]==g["model"]=="7B" and g["inputs"][0]==raw and h["panel"]==g["panel"]
    rows=images(h["panel"])
    base=read_jsonl(parent_file(raw,"read.jsonl"))
    prior=read_jsonl(parent_file(nr,"answers.jsonl"))
    qs=list(qa().values())
    e,rd=setup("7B",ids,WORDS,index=2)
    assert rd.ids==g["tokens"]==h["tokens"]
    start=time.monotonic()
    with (OUT/"answers.jsonl").open("x") as f:
        for i,(r,z,a) in enumerate(zip(rows,base,prior,strict=True)):
            expired()
            assert r["ticket"]==z["ticket"]==a["ticket"]
            im=load_rgb(r)
            p=e.prepare(im,392,taps=(16,),prompt=qs[0])
            assert recover(e,p)==z["meta"]["392"]["repair"]
            assert tensor_hash(p["visual"])==z["meta"]["392"]["native"]
            ts=templates(e,p,im,qs,True,WORDS,not i)
            assert [t["template"] for t in ts]==z["arms"]["full"]["templates"]
            obs=evaluator(e,rd,p,ts,a)
            print(json.dumps(dict(ticket=r["ticket"],**obs),allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(i+1,len(rows),round(time.monotonic()-start,1),[v["max_error"] for v in obs["checks"].values()])
    save("summary.json",dict(inputs=ids,panel=h["panel"],n=len(rows),model="7B",sources=sources,modes=modes,
                             keys=KEYS,words=WORDS,tokens=rd.ids,cap=LIMIT,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
