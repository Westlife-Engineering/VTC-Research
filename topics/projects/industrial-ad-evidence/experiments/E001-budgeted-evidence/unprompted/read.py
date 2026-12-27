"""OJ01. No examples, defect names, direction words or candidate lists in the questions."""
import json
import sys
import time

import torch

from amend.read import variants
from batchcode.recheck import make
from common import OUT,expired,save,parent_file,read_jsonl
from engine import tensor_hash
from fruitqa.read import setup
from multitask.read import prepare
from scorecard import parents,read
from unprompted.lock import ARMS,ORDER,LIMIT,jobs
from unprompted.rubric import questions


def extract(e,rd,p,ts,v,ix,name,check):
    assert len(ts)==4
    ans = rd.run(p,ts,v,ix,name,(0,3) if check and len(ix) else (),LIMIT)
    for item in ans:
        del item["mass"],item["scores"]
    return dict(zip(ORDER,ans,strict=True))


@torch.inference_mode()
def main():
    model, = sys.argv[1:]
    ids = parents()
    e,rd = setup(model,ids,("A","B"))
    previous = ids[2:4] if model=="7B" else ids[1:3]
    old = {}
    for r in previous:
        assert read(r)["model"]==model and read(r)["inputs"][0]==read(ids[0])["inputs"][0]
        old.update({item["ticket"]:item for item in read_jsonl(parent_file(r,"edits.jsonl"))})
    rows = jobs(ids[0])
    ctrl = {}
    audit = []
    begin = time.monotonic()
    with (OUT/"open.jsonl").open("x") as file:
        for i,r in enumerate(rows):
            expired()
            pre = old[r["ticket"]]
            assert r["sha256"]==pre["image"]
            c = r["category"]
            q = questions(c)
            assert tuple(q)==ORDER
            im,p,n,z = prepare(e,r)
            ts = [make(e,p,a,True,im if c not in ctrl else None) for a in q.values()]
            assert sorted(ts[2]["ids"][0].tolist())==sorted(ts[3]["ids"][0].tolist())
            record = dict(ticket=r["ticket"],digest=r["sha256"],templates=[t["template"] for t in ts],arms={})
            for arm,v,ix in variants(p["visual"],z):
                if arm not in ARMS:
                    continue
                assert tensor_hash(v)==pre["arms"][arm]["content"] and ix.tolist()==pre["arms"][arm]["ids"]
                name = "recovered" if arm=="full" and p["repair"] else arm
                outputs = extract(e,rd,p,ts,v,ix,name,not i)
                record["arms"][arm] = outputs
                if not i and name=="full":
                    for j in (0,3):
                        t = ts[j]
                        fresh = e.model.generate(input_ids=t["ids"],attention_mask=t["mask"],pixel_values=p["pixels"],
                                image_grid_thw=p["grid"],max_new_tokens=LIMIT,repetition_penalty=1.,do_sample=False,use_cache=True)
                        seq = fresh[0,t["ids"].shape[1]:].tolist()
                        audit.append(dict(task=ORDER[j],tokens=seq,identical=seq==outputs[ORDER[j]]["tokens"]))
            print(json.dumps(record,ensure_ascii=False,separators=(",",":")),file=file,flush=True)
            if c not in ctrl:
                tt = [make(e,p,a,False) for a in q.values()]
                ctrl[c] = extract(e,rd,p,tt,v[:0],ix[:0],"blind",False)
            print(i+1,len(rows),rd.calls,round(time.monotonic()-begin,2))
    assert len(rows)==24 and rd.calls==len(rows)*len(ARMS)+len(ctrl)
    save("blind.json",ctrl)
    save("summary.json",dict(inputs=ids,n=len(rows),model=model,arms=ARMS,cap=LIMIT,checks=rd.checks,
           calls=rd.calls,native=audit,peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
