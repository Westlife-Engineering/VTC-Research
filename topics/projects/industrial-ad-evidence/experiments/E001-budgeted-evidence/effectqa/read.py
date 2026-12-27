"""PQ01. One picture, three separate tasks with common prompts. Two image-free controls."""
import json
import time
import torch

from attentionqa.mass import representation
from common import OUT,expired,save
from effectqa.panel import FIELDS,restore
from effectqa.questions import FLAGS,questions
from engine import tensor_hash
from fruitqa.read import setup,templates
from handbook.read import process
from multitask.panel import rgb
from scorecard import parents

LETTERS = ("A","B")


def case(e,rd,d,side,r,verify):
    im,p = process(e,rgb(r),392)
    qs = questions(d,side)
    ts = templates(e,p,im,qs[:6],True,LETTERS,verify)
    bs = templates(e,p,None,qs[6:],False,LETTERS,verify)
    meta = [(t["template"],tensor_hash(t["ids"]),tensor_hash(t["pos"]),t["text"]) for t in ts+bs]
    item = dict(image=r["sha256"],meta=meta,repair=p["repair"],arms={})
    for arm in ("full","mean","text"):
        if arm=="text":
            u,ix,seq = p["visual"][:0],torch.arange(0,device=e.device),bs
        else:
            u,ix = representation(p["visual"],arm)
            seq = ts
        check = (0,2,4) if verify and arm!="text" and not p["repair"] else ()
        answers = rd.run(p,seq,u,ix,arm,check,cap=8)
        if verify and arm=="text":
            t = seq[0]
            native = e.model.generate(input_ids=t["ids"],attention_mask=t["mask"],
                                      do_sample=False,repetition_penalty=1.,max_new_tokens=8,use_cache=True)
            assert answers[0]["tokens"]==native[0,len(t["ids"][0]):].tolist()
        item["arms"][arm] = dict(content=tensor_hash(u),ix=ix.tolist(),answers=answers)
    return item


@torch.inference_mode()
def main():
    ids = parents()
    jobs = restore(ids[0])
    assert len(jobs)==62 and len(set().union(*FLAGS.values()))==17
    e,rd = setup("7B",ids,LETTERS)
    start = time.monotonic()
    with (OUT/"cases.jsonl").open("x") as f:
        for i,(d,rows) in enumerate(jobs):
            expired()
            pair = [case(e,rd,d,j,r,i==0) for j,r in enumerate(rows)]
            a,b = pair
            assert a["meta"][:6]==b["meta"][:6] and all(
                x!=y for x,y in zip(a["meta"][6:],b["meta"][6:],strict=True))
            for arm in ("full","mean"):
                assert a["arms"][arm]["content"]!=b["arms"][arm]["content"]
            print(json.dumps(dict(uid=d["uid"],cases=pair),allow_nan=False),file=f,flush=True)
            if not i%4:
                print(i+1,len(jobs),round(time.monotonic()-start,1))
    assert rd.calls==len(jobs)*6 and len(rd.checks)==12
    save("summary.json",dict(inputs=ids,model="7B",fields=FIELDS,n=len(jobs),letters=rd.ids,
         checks=rd.checks,calls=rd.calls,cap=8,device_map=e.mapping,flags=FLAGS,side=392,
         peak=[torch.cuda.max_memory_allocated(i) for i in (0,1)]))


if __name__=="__main__":
    main()
