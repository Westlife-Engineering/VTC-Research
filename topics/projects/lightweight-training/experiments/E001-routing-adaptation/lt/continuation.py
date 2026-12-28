"""Verify the loaded checkpoint and the actual prefix before continuing an E001 training job."""
import gzip
import json
from pathlib import Path
import random

import numpy as np
import torch

from .locks import ROOT, digest


def same(x, y):
    if torch.is_tensor(x):
        return torch.is_tensor(y) and x.dtype==y.dtype and torch.equal(x.detach().cpu(),y.detach().cpu())
    if isinstance(x, np.ndarray):
        return isinstance(y,np.ndarray) and x.dtype==y.dtype and np.array_equal(x,y)
    if type(x) is not type(y):
        return False
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(same(x[k],y[k]) for k in x)
    if isinstance(x,(tuple,list)):
        return len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
    return x==y


def protocol(c):
    # Source snapshots differ across launches. The previous bytes and current bytes are both kept.
    skip={"source_hash","source_dir","parents","resume","resume_sha256","soft_limit","timeout_seconds"}
    return {k:v for k,v in c.items() if k not in skip}


def inputs(d,c,stream,start,end):
    n=c["objects_per_step"]
    updates=[json.loads(line) for line in (d/"updates.jsonl").read_text().splitlines()]
    if [u["step"] for u in updates]!=list(range(start+1,end+1)):
        raise ValueError("optimizer step coverage")
    from collections import Counter
    count=Counter()
    losses=[]
    with gzip.open(d/"inputs.jsonl.gz","rt") as rows:
        for i,(s,line) in enumerate(zip(stream[n*start:n*end],rows,strict=True),start=start*n):
            item=json.loads(line)
            if any(item[k]!=v for k,v in s.items()) or item["step"]!=i//n:
                raise ValueError("actual training order mismatch")
            slots=item["slots"]
            if [len(z["idx"]) for z in slots]!=[*c["ref_k"],s["k"]]:
                raise ValueError("actual token budget mismatch")
            ce=np.asarray(item["ce"],dtype=float)
            if len(ce)!=len(s["qids"]) or not np.isfinite(ce).all():
                raise ValueError("missing or invalid losses")
            losses.append(float(ce.mean()))
            count[s["route"]]+=1
    if not np.allclose(np.asarray(losses).reshape(-1,n).mean(1),[u["ce"] for u in updates],
                       rtol=1e-5,atol=1e-6):
        raise ValueError("logged losses disagree")
    return dict(events=len(losses),routes=dict(count),first_step=start,last_step=end,
                updates_sha256=digest(d/"updates.jsonl"),inputs_sha256=digest(d/"inputs.jsonl.gz"))


def verify(c,out,state,model,opt,sched,stream,stream_hash):
    from .learn import model_hash
    from .worker import put,note
    path=Path(c["resume"])
    d=path.parent
    assert d.parent==ROOT/"runs" and d.name in c["parents"] and digest(path)==c["resume_sha256"]
    read=lambda f:json.loads((d/f).read_bytes())
    old=read("config.json")
    assert old["action"]=="train" and protocol(old)==protocol(c)
    assert read("request.json")["config_sha256"]==digest(d/"config.json")
    assert read("exit.json")["status"]=="incomplete" and read("exit.json")["rc"]==75
    prev=read("result.json")
    assert not prev["complete"] and prev["step"]==state["step"]<prev["total_steps"]
    assert prev["stream"]==state["stream"]==stream_hash and prev["model_hash"]==model_hash(model)
    assert digest(d/"stream.json")==digest(out/"stream.json") and read("stream.json")==stream
    assert path.name==f'step-{prev["step"]:05d}.pt'
    assert any(v["model"]==prev["model_hash"] and v["sha256"]==c["resume_sha256"]
               for v in (json.loads(s) for s in (d/"stdout.log").read_text().splitlines()
                         if s.startswith('{"saved"') and path.name in s))
    if (d/"evidence.json").exists():
        assert read("evidence.json")[path.name]["sha256"]==c["resume_sha256"]
    actual=inputs(d,old,stream,prev["initial_step"],prev["step"])
    assert actual["routes"]==prev["training_routes"]
    values=dict(weights=model.state_dict(),opt=opt.state_dict(),scheduler=sched.state_dict(),
                random=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state())
    checks={k:same(v,state[k]) for k,v in values.items()}
    assert all(checks.values()),checks
    log=dict(parent=d.name,step=state["step"],checkpoint=c["resume_sha256"],model=prev["model_hash"],
             source_before=old["source_hash"],source_after=c["source_hash"],checks=checks,actual=actual)
    put(out,"continuation.json",log)
    note(resumed=d.name,initial_step=state["step"],state=checks)

