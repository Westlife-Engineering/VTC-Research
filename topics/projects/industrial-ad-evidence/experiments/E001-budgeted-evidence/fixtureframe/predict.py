"""RH01. Greedy letters for every orientation, with and without the explicit map."""
import json
import sys
import time

import torch

from amend.panel import queries
from attentionqa.mass import representation
from common import OUT, expired, save
from engine import tensor_hash
from fixtureframe.panel import SOURCE, suite
from fruitqa.read import setup, templates
from multitask.panel import rgb
from multitask.precision import recover
from scorecard import parents, read

CAP = 3


def run_batch(rd,p,ts,v,ix,name,verify=False):
    answers = {}
    for start in range(0,len(ts),6):
        keys = list(ts)[start:start+6]
        out = rd.run(p,[ts[k] for k in keys],v,ix,name,(0,) if verify else (),cap=CAP)
        answers.update(zip(keys,out,strict=True))
    return answers


@torch.inference_mode()
def main():
    ids = parents()
    model, = sys.argv[1:]
    prompts = suite()
    assert read(ids[0])["inputs"]==[SOURCE] and read(ids[0],"prompts.json")==prompts
    panel = read(ids[0],"panel.json")
    jobs = queries(SOURCE)
    e,rd = setup(model,ids,("A","B"))
    seen,ctrl = {},{}
    start = time.monotonic()
    with (OUT/"read.jsonl").open("x") as f:
        for i,(j,t) in enumerate(zip(jobs,panel,strict=True)):
            expired()
            assert j["ticket"]==t["ticket"] and j["sha256"]==t["image"]
            axis = t["axis"]
            im = rgb(j)
            p = e.prepare(im,392,taps=(16,))
            fix = recover(e,p)
            if axis not in seen:
                q = prompts[axis]
                seen[axis] = dict(zip(q,templates(e,p,im,list(q.values()),True,("A","B"),True),strict=True))
            rec = dict(ticket=j["ticket"],image=j["sha256"],pixels=tensor_hash(p["pixels"]),repair=fix,arms={})
            for arm,k in (("full",196),("mean",49)):
                v,ix = representation(p["visual"],arm)
                assert v.shape==(k,e.width) and len(ix)==k
                name = "recovered" if fix and arm=="full" else arm
                out = run_batch(rd,p,seen[axis],v,ix,name,i<2)
                rec["arms"][arm] = dict(content=tensor_hash(v),selected=ix.tolist(),answers=out)
            if not i:
                for a,q in prompts.items():
                    if len(a)==1:
                        continue
                    ts = dict(zip(q,templates(e,p,None,list(q.values()),False,("A","B"),True),strict=True))
                    ctrl[a] = run_batch(rd,p,ts,v[:0],ix[:0],"blind")
                save("text.json",ctrl)
            print(json.dumps(rec,allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(i+1,len(panel),rd.calls,round(time.monotonic()-start,2))
    assert len(seen)==2 and len(ctrl)==4 and len(panel)==72
    save("summary.json",dict(inputs=ids,model=model,n=len(panel),calls=rd.calls,cap=CAP,checks=rd.checks,
        ids=rd.ids,templates={a:{k:t["template"] for k,t in ts.items()} for a,ts in seen.items()},
        peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())],
        devices=getattr(e.model,"hf_device_map",{}).__str__()))


if __name__=="__main__":
    main()
