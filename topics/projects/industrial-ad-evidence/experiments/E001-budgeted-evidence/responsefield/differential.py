"""MX01. Linearize the frozen model at observed and interpolated visual rows.
No parameter gradients, optimizer or access to correct alternatives."""
import json
import sys
import time

import torch

from common import OUT,expired,save
from contrast.language import Sharded
from engine import Engine,tensor_hash
from multitask.panel import panel
from multitask.read import prepare,selectors
from multitask.vqa import Answer,template
from scorecard import parents,read
from stageqa.stages import average

POINTS = ("query","middle","normal")


def differentials(y,x):
    """Rows of the Jacobian of centered scores via n-1 vector-Jacobian products."""
    assert len(y)>=2 and y.ndim==1
    parts = [torch.zeros_like(x,dtype=torch.float32)]
    for i in range(1,len(y)):
        g, = torch.autograd.grad(y[i]-y[0],x,retain_graph=i+1<len(y))
        parts.append(g.float())
    w = torch.stack(parts,1)
    assert torch.isfinite(w).all()
    return w-w.mean(1,keepdim=True)


def projected(j,delta):
    return (j*delta.float()[:,None,:]).sum(-1)


def trace(e,rd,t,n,orig,ref,ids,mode):
    a,b = orig.float(),ref.float()
    mids = {"query":orig,"middle":((a+b)*.5).half(),"normal":ref}
    x = mids[mode].detach().requires_grad_()
    args = e.assemble(t,x,ids)
    out = e.lm(**args).last_hidden_state
    scores = e.model.lm_head(out[:,-1].to(rd.head))[0,rd.letter].float()
    g = differentials(scores[:n],x)
    # Compare answer-independent norms with and without a separate normal image.
    fields = dict(endpoint=scores.detach().tolist(),diff=projected(g,a-b).tolist(),
                  row=tensor_hash(x),peak=float(g.abs().max()))
    if mode=="query":
        fields.update(zero=projected(g,a).tolist(),own_mean=projected(g,a-a.mean(0)).tolist(),
                      norm=g.norm(dim=2).tolist(),signal=a.norm(dim=1).tolist(),
                      contrast=(a-b).norm(dim=1).tolist())
    return fields


def item(e,rd,r,check):
    with torch.no_grad():
        im,p,n,z = prepare(e,r)
        _,tiles,ids,_,_ = selectors(z)
        q,ref = [average(obj["visual"],tiles) for obj in (p,n)]
        ts = [template(e,p,im,v["prompt"],check) for v in r["questions"]]
    rows = []
    for prompt,t in zip(r["questions"],ts,strict=True):
        expired()
        k = len(prompt["options"])
        trial = {u:trace(e,rd,t,k,q,ref,ids,u) for u in POINTS}
        assert trial["query"]["row"]==tensor_hash(q) and trial["normal"]["row"]==tensor_hash(ref)
        rows.append(trial)
    assert all(w.grad is None for w in e.model.parameters())
    return dict(id=r["id"],image=r["sha256"],normal=r["reference_sha256"],query=tensor_hash(q),
                source=tensor_hash(ref),positions=ids.tolist(),template=[t["template"] for t in ts],
                questions=[v["id"] for v in r["questions"]],fields=rows)


def main():
    model,src = sys.argv[1:]
    assert model in ("3B","7B")
    ps = parents()
    e = Engine() if model=="3B" else Sharded(read(ps[1])["source"])
    e.model.requires_grad_(False)
    assert torch.is_grad_enabled() and not any(m.training for m in e.model.modules())
    rd = Answer(e)
    jobs = [r for r in panel(ps[0],"pilot",src) if r["status"]=="abnormal"]
    start = time.monotonic()
    with (OUT/"different.jsonl").open("x") as f:
        for i,r in enumerate(jobs):
            data = item(e,rd,r,not i)
            print(json.dumps(data,separators=(",",":"),allow_nan=False),file=f,flush=True)
            print(i+1,len(jobs),round(time.monotonic()-start,1),torch.cuda.max_memory_allocated(0))
    save("summary.json",dict(inputs=ps,panel=ps[0],n=len(jobs),src=src,points=POINTS,tokens=rd.ids,model=model,
                             n_vjp=sum(len(q["options"])-1 for r in jobs for q in r["questions"])*len(POINTS),
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
