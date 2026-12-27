"""MR02. Apply answer-blind maps to real 7-block exchanges and 7-row compression."""
from hashlib import sha256
import json
import sys
import time

import numpy as np
import torch

from common import OUT,expired,parent_file,read_jsonl,save
from contrast.language import Sharded
from engine import Engine,tensor_hash
from multitask.exchange_score import TASKS
from multitask.grade import TASK
from multitask.panel import panel
from multitask.read import prepare,selectors
from multitask.vqa import Answer,template
from responsefield.estimate import top,K
from scorecard import parents,read
from stageqa.stages import average

ROUTES = (*TASKS,"own","shared","loo","transfer","b16","oracle_box","random")
ARMS = ("add","drop","short","control")
SEED = "MR02/7/v1"


def labels(r):
    lab = [TASK[t["task"]] for t in r["questions"]]
    lab[lab.index("ad")] = "ad.bad"
    assert len(lab)==len(TASKS) and set(lab)==set(TASKS)
    return lab


def load_fields(rid):
    # Intentionally discard signed/gold projections and retain only class-symmetric weights.
    rows = read_jsonl(parent_file(rid,"fields.jsonl"))
    assert len(rows)==read(rid)["n"]
    return {d["id"]:(d["plan"],{k:np.asarray(v) for k,v in d["weights"].items()}) for d in rows}


def choices(r,query,other):
    h,w = query[r["id"]]
    h2,v = other[r["id"]]
    assert h==h2 and np.array_equal(w["oracle_box"],v["oracle_box"])
    task = labels(r)
    seed = int(sha256((SEED+"/"+r["id"]).encode()).hexdigest()[:16],16)
    rnd = np.random.default_rng(seed).permutation(49)
    out = {}
    for route in ROUTES:
        a = []
        for t in task:
            if route=="own":
                s = w[t]
            elif route=="transfer":
                s = v[t]
            elif route=="loo":
                s = np.mean([w[z] for z in TASKS if z!=t],0)
            elif route=="random":
                s = rnd
            else:
                s = w[route]
            a.append(top(s))
        out[route] = np.array(a)
        assert out[route].shape==(len(task),K)
    assert all(np.array_equal(out[t][i],out["own"][i]) for i,t in enumerate(task))
    return out


def replace(q,ref,ids,select):
    b,k = select.shape
    assert k==K and len(ids)==len(q)==len(ref)==49
    assert (select[:,1:]>select[:,:-1]).all()
    keep = torch.zeros((b,49),device=q.device,dtype=torch.bool)
    keep.scatter_(1,select,True)
    yield "add",torch.where(keep[:,:,None],q,ref),ids
    yield "drop",torch.where(keep[:,:,None],ref,q),ids
    yield "short",q[select],ids[select]
    yield "control",ref[select],ids[select]


def run_one(e,rd,r,w,v,check):
    im,p,n,z = prepare(e,r)
    _,tiles,ids,_,_ = selectors(z)
    q,ref = [average(item["visual"],tiles) for item in (p,n)]
    ts = [template(e,p,im,x["prompt"],check) for x in r["questions"]]
    row = dict(id=r["id"],image=r["sha256"],normal=r["reference_sha256"],
               query=tensor_hash(q),source=tensor_hash(ref),positions=ids.tolist(),
               questions=[a["id"] for a in r["questions"]],template=[t["template"] for t in ts],
               base={},arms={})
    for kind,content in (("query",q),("normal",ref)):
        row["base"][kind] = rd.run(p,ts,content,ids,"mean",(0,) if check else ())
    for name,sel in choices(r,w,v).items():
        expired()
        a = dict(selected=sel.tolist())
        for arm,value,ix in replace(q,ref,ids,torch.tensor(sel,device=q.device)):
            do_check = check and name=="own"
            a[arm] = dict(content=tensor_hash(value),coords=ix.tolist(),
                          answers=rd.run(p,ts,value,ix,arm,(0,4) if do_check else ()))
        row["arms"][name] = a
    return row


@torch.inference_mode()
def main():
    model,src = sys.argv[1:]
    assert model in ("3B","7B")
    ids = parents()
    p = ids[1:3] if model=="3B" else ids[2:4]
    assert [read(k)["model"] for k in p]==[model,"3B" if model=="7B" else "7B"]
    jobs = [r for r in panel(ids[0],"pilot",src) if r["status"]=="abnormal"]
    w,v = map(load_fields,p)
    e = Engine() if model=="3B" else Sharded(read(ids[1])["source"])
    rd = Answer(e)
    begin = time.monotonic()
    with (OUT/"reapply.jsonl").open("x") as f:
        for i,r in enumerate(jobs):
            d = run_one(e,rd,r,w,v,i==0)
            print(json.dumps(d,separators=(",",":"),allow_nan=False),file=f,flush=True)
            print(i+1,len(jobs),rd.calls,round(time.monotonic()-begin,2))
    save("summary.json",dict(inputs=ids,fields=p,panel=ids[0],src=src,model=model,n=len(jobs),k=K,seed=SEED,
                             tokens=rd.ids,cap=8,checks=rd.checks,calls=rd.calls,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
