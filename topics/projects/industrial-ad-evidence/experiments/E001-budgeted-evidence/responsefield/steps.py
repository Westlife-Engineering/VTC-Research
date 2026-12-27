"""MX02. Same independent signs, varying continuous distance from the midpoint."""
import json
import sys
import time

import torch

from common import OUT,expired,save,sha
from engine import Engine,tensor_hash
from multitask.panel import panel
from multitask.read import prepare,selectors
from multitask.vqa import Answer,template
from responsefield.probe import design,N,HOLD
from scorecard import parents
from stageqa.stages import average

STEPS = (1,2,4,8,32,128)


def move(a,b,s,n):
    assert n>=1 and a.shape==b.shape
    v = (a.float()+b.float())*.5
    d = (a.float()-b.float())*(.5/n)
    plus,minus = (v+s*d).half(),(v-s*d).half()
    if n==1:
        assert torch.equal(plus,torch.where(s>0,a,b)) and torch.equal(minus,torch.where(s>0,b,a))
    return plus,minus


@torch.inference_mode()
def main():
    model,src = sys.argv[1:]
    assert model=="3B"
    panel_id = parents()[0]
    jobs = [r for r in panel(panel_id,"pilot",src) if r["status"]=="abnormal"]
    e = Engine()
    rd = Answer(e)
    start = time.monotonic()
    with (OUT/"curves.jsonl").open("x") as f:
        for i,r in enumerate(jobs):
            im,p,n,z = prepare(e,r)
            _,tiles,ix,_,_ = selectors(z)
            a,b = [average(t["visual"],tiles) for t in (p,n)]
            x = design(r["id"])
            ts = [template(e,p,im,t["prompt"],i==0) for t in r["questions"]]
            out = dict(id=r["id"],query=tensor_hash(a),source=tensor_hash(b),positions=ix.tolist(),
                       image=r["sha256"],normal=r["reference_sha256"],plan=sha(x.tobytes()),
                       questions=[q["id"] for q in r["questions"]],template=[t["template"] for t in ts],curves={})
            for k in STEPS:
                expired()
                obs = []
                for j,row in enumerate(x[N:]):
                    sign = torch.as_tensor(row[:,None],device=a.device)
                    u,v = move(a,b,sign,k)
                    result = []
                    for value in (u,v):
                        ans = rd.run(p,ts,value,ix,"step",(0,4) if not i+j else (),cap=1)
                        result.append(dict(scores=[w["scores"] for w in ans],top=[w["tokens"][0] for w in ans]))
                    coarse = (u.float()-v.float())*k
                    exact = sign*(a.float()-b.float())
                    obs.append(dict(pair=result,relative=float((coarse-exact).norm()/exact.norm())))
                out["curves"][str(k)] = obs
            print(json.dumps(out,separators=(",",":"),allow_nan=False),file=f,flush=True)
            print(i+1,len(jobs),rd.calls,round(time.monotonic()-start,2))
    save("summary.json",dict(inputs=parents(),panel=panel_id,model=model,n=len(jobs),src=src,
                             steps=STEPS,checks=rd.checks,tokens=rd.ids,hold=HOLD,calls=rd.calls))


if __name__=="__main__":
    main()
