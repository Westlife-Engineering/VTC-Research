"""PJ02. Keep each item independent and batch reports from one product."""
import json
import time
from collections import defaultdict

import torch
from attentionqa.mass import representation
from batchcode.recheck import make
from common import OUT,expired,parent_file,read_jsonl,save
from engine import tensor_hash
from fruitqa.read import setup
from multitask.read import prepare
from reporttime.design import WORDS,FREE_CAP,prompt
from reporttime.read import evaluate,plans
from scorecard import parents,read
from unprompted.lock import jobs

@torch.inference_mode()
def main():
    ids=parents()
    assert read(ids[4])["mode"]=="control" and read(ids[4])["inputs"][:4]==ids[:4]
    rows=jobs(ids[0])
    products=defaultdict(list)
    prev=read(ids[2])["inputs"][2:4]
    prior={r["ticket"]:r for par in prev for r in read_jsonl(parent_file(par,"edits.jsonl"))}
    for r in rows:
        assert r["sha256"]==prior[r["ticket"]]["image"]
        products[r["category"]].append(r)
    assert len(products)==6 and all(len(group)==4 for group in products.values())
    e,rd=setup("7B",ids,WORDS)
    start=time.monotonic()
    records={}
    for i,(c,group) in enumerate(products.items()):
        expired()
        batch=[]
        for r in group:
            im,p,_,_=prepare(e,r)
            for f in (True,False):
                make(e,p,prompt(c,f),True,im)
            batch.append(p)
            records[r["ticket"]]=dict(ticket=r["ticket"],sha256=r["sha256"],category=c,repair=p["repair"],arms={})
        plan=plans(e,batch[0],c,True)
        joint={(j,name):cfg for j in range(4) for name,cfg in plan.items()}
        for arm in ("full","mean"):
            tensor=[]
            for r,p in zip(group,batch,strict=True):
                v,ix=representation(p["visual"],arm)
                old=prior[r["ticket"]]["arms"][arm]
                assert tensor_hash(v)==old["content"] and ix.tolist()==old["ids"]
                tensor.extend([v]*len(plan))
            ans=evaluate(e,rd,batch[0],joint,torch.stack(tensor),ix,arm,True,not i)
            for j,r in enumerate(group):
                output={name:ans["answers"][j,name] for name in plan}
                for name in ("first","last"):
                    a,b=[output[name+"_"+k] for k in ("all","off")]
                    assert a["tokens"][0]==b["tokens"][0] and a["scores"]==b["scores"]
                records[r["ticket"]]["arms"][arm]=dict(k=ans["k"],start=ans["start"],size=ans["size"],
                    templates=ans["templates"][4*j:4*j+4],ranges=ans["ranges"][4*j:4*j+4],answers=output)
            if not i and arm=="full" and not batch[0]["repair"]:
                t=plan["last_all"][0]
                p=batch[0]
                fresh=e.model.generate(input_ids=t["ids"],attention_mask=t["mask"],pixel_values=p["pixels"],
                    image_grid_thw=p["grid"],max_new_tokens=FREE_CAP,repetition_penalty=1.,do_sample=False,use_cache=True)
                seq=fresh[0,t["ids"].shape[1]:].tolist()
                rd.checks.append(dict(native_generate=seq,same=seq==ans["answers"][0,"last_all"]["tokens"]))
        print(i+1,6,round(time.monotonic()-start,2))
    with (OUT/"outputs.jsonl").open("x") as f:
        for r in rows:
            print(json.dumps(records[r["ticket"]],separators=(",",":"),allow_nan=False),file=f)
    save("summary.json",dict(inputs=ids,model="7B",mode="free",words=WORDS,tokens=rd.ids,n=len(rows),
        cap=FREE_CAP,calls=rd.calls,checks=rd.checks,batch=16,
        peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))
if __name__=="__main__":
    main()
