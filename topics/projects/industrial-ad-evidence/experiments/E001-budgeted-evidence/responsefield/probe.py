"""MR01. Image-wise randomized complementary replacements on shared visual rows."""
from hashlib import sha256
import json
import sys
import time

import numpy as np
from scipy.linalg import hadamard
import torch

from common import OUT,expired,save,sha
from contrast.language import Sharded
from engine import Engine,tensor_hash
from multitask.panel import panel
from multitask.read import prepare,selectors
from multitask.vqa import Answer,template
from scorecard import parents,read
from stageqa.stages import average

SEED = "MR01/20261227"
N,HOLD = 64,16


def design(name,rep=0):
    # Column signs remove the special all-ones row and avoid tying the all-query
    # direction to a single design contrast. No output/answer or spatial labels enter.
    s = int(sha256((SEED+"/"+str(rep)+"/"+name).encode()).hexdigest()[:16],16)
    rng = np.random.default_rng(s)
    h = hadamard(N,dtype=np.int8)
    basis = h[:,rng.permutation(np.arange(1,N))[:49]]*rng.choice([-1,1],49)
    assert np.array_equal(basis.T@basis,N*np.eye(49))
    assert (basis.sum(0)==0).all()
    test = rng.choice([-1,1],size=(HOLD,49))
    x = np.vstack([basis,test])
    assert len(np.unique(np.vstack([x,-x]),axis=0))==2*len(x)
    return x.astype(np.int8)


def probe(e,rd,r,validate,rep):
    im,p,n,score = prepare(e,r)
    _,tiles,ids,_,_ = selectors(score)
    q,ref = [average(item["visual"],tiles) for item in (p,n)]
    ts = [template(e,p,im,v["prompt"],validate) for v in r["questions"]]
    plan = design(r["id"],rep)
    masks = torch.as_tensor(plan>0,device=e.device)
    obs = dict(id=r["id"],image=r["sha256"],normal=r["reference_sha256"],
               query=tensor_hash(q),source=tensor_hash(ref),positions=ids.tolist(),values=score.tolist(),
               template=[t["template"] for t in ts],questions=[v["id"] for v in r["questions"]],
               plan=sha(plan.tobytes()),runs=[],base={})
    for source,row in (("query",q),("normal",ref)):
        result = rd.run(p,ts,row,ids,"mean",(0,len(ts)-1) if validate else (),cap=1)
        obs["base"][source] = dict(scores=[x["scores"] for x in result],top=[x["tokens"][0] for x in result])
    for j,mask in enumerate(masks):
        if not j%8:
            expired()
        pair = []
        for pick in (mask,~mask):
            v = torch.where(pick[:,None],q,ref)
            ans = rd.run(p,ts,v,ids,"mixed",cap=1)
            pair.append(dict(scores=[x["scores"] for x in ans],top=[x["tokens"][0] for x in ans]))
        obs["runs"].append(pair)
    return obs


@torch.inference_mode()
def main():
    model,src,rep = sys.argv[1:]
    rep = int(rep)
    assert model in ("3B","7B")
    jobs = [r for r in panel(parents()[0],"pilot",src) if r["status"]=="abnormal"]
    e = Engine() if model=="3B" else Sharded(read(parents()[1])["source"])
    rd = Answer(e)
    begin = time.monotonic()
    with (OUT/"random.jsonl").open("x") as f:
        for i,row in enumerate(jobs):
            expired()
            data = probe(e,rd,row,i==0,rep)
            print(json.dumps(data,separators=(",",":"),allow_nan=False),file=f,flush=True)
            print(i+1,len(jobs),rd.calls,round(time.monotonic()-begin,1))
    save("summary.json",dict(inputs=parents(),panel=parents()[0],model=model,src=src,n=len(jobs),rep=rep,
                             pairs=N,hold=HOLD,tokens=rd.ids,seed=SEED,checks=rd.checks,calls=rd.calls,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
