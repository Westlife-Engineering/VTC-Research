"""NQ01. True greedy continuations without original question text or inventory labels."""
import json,time
import torch

from attentionqa.mass import representation
from common import OUT,expired,save
from engine import tensor_hash
from fruitqa.read import LIMIT,setup,templates,infer
from locofields.data import load_rgb
from multitask.precision import recover
from repairqa.design import ARMS,KEYS,WORDS,images,qa
from scorecard import parents


@torch.inference_mode()
def main():
    ids=parents()
    rows=images(ids[0])
    e,rd=setup("7B",ids,WORDS)
    qs=list(qa().values())
    start=time.monotonic()
    with (OUT/"read.jsonl").open("x") as f:
        for i,r in enumerate(rows):
            expired()
            arms,meta={},{}
            im=load_rgb(r)
            for side,methods in ((392,ARMS[:3]),(196,ARMS[3:])):
                p=e.prepare(im,side,taps=(16,),prompt=qs[0])
                p["repair"]=recover(e,p)
                meta[side]=dict(native=tensor_hash(p["visual"]),pixels=tensor_hash(p["pixels"]),repair=p["repair"])
                ts=templates(e,p,im,qs,True,WORDS,not i)
                assert torch.equal(ts[0]["ids"],p["ids"]) and torch.equal(ts[0]["pos"],p["pos"])
                for k in methods:
                    if k=="small":
                        v,ix=p["visual"],torch.arange(p["n"],device=e.device)
                    else:
                        v,ix=representation(p["visual"],k)
                    if k=="mean":
                        means=v
                    elif k=="raster":
                        assert torch.equal(v,means[(ix//28)*7+(ix%14)//2])
                    arms[k]=infer(rd,p,ts,v,ix,k,not i)
                if not i and side==392:
                    seq=templates(e,p,None,qs,False,WORDS,True)
                    blind=infer(rd,p,seq,v[:0],ix[:0],"blind",False)
                    for j in (0,len(seq)-1):
                        ids0=seq[j]["ids"]
                        native=e.model.generate(input_ids=ids0,attention_mask=seq[j]["mask"],do_sample=False,
                                   repetition_penalty=1.,max_new_tokens=LIMIT,use_cache=True)
                        assert blind["answers"][j]["tokens"]==native[0,len(ids0[0]):].tolist()
                    save("blind.json",blind)
            assert tuple(arms)==ARMS
            if i==0:
                assert len(rd.checks)==12
                print("smoke",rd.checks)
            print(json.dumps(dict(ticket=r["ticket"],sha256=r["sha256"],meta=meta,arms=arms),
                             separators=(",",":"),allow_nan=False),file=f,flush=True)
            print(i+1,len(rows),rd.calls,round(time.monotonic()-start,1))
    save("summary.json",dict(inputs=ids,model="7B",n=len(rows),calls=rd.calls,keys=KEYS,methods=ARMS,
           cap=LIMIT,checks=rd.checks,prompts=qa(),words=WORDS,tokens=rd.ids,
           peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
