"""MF01z. Localize a nonfinite read without treating a partial panel as a score."""
from collections import defaultdict
import torch
from common import expired, save
from engine import Engine
from multitask.panel import panel
from multitask.read import prepare, variants
from multitask.vqa import template, Answer
from scorecard import parents


def stat(x):
    if isinstance(x,tuple):
        x = x[0]
    scalar = x.float().detach()
    return dict(finite=bool(torch.isfinite(scalar).all()),max=float(scalar.nan_to_num(0.,0.,0.).abs().max()),
                bad=int((~torch.isfinite(scalar)).sum()),shape=list(x.shape))


@torch.inference_mode()
def main():
    rows = panel(parents()[0],"rest","13")
    e = Engine()
    r = rows[39]
    im,p,n,val = prepare(e,r)
    vstats = {k:stat(u) for k,u in {"q":p["visual"],"r":n["visual"],"raw":p["pixels"],"val":val}.items()}
    print(vstats)
    ts = [template(e,p,im,q["prompt"],True) for q in r["questions"]]
    rd = Answer(e)
    traces = []
    outputs = []
    active = []
    for i,block in enumerate(e.lm.layers,1):
        for key,m in (("attn",block.self_attn),("mlp",block.mlp),("layer",block)):
            def trace(module,args,out,i=i,key=key):
                y = out[0] if isinstance(out,tuple) else out
                a = y.abs().flatten(1).amax(1)
                active.append((i,key,y.shape[1],a))
            traces.append(m.register_forward_hook(trace))
    def trial(name,v,ix,items,num):
        active.clear()
        try:
            rd.run(p,items,v,ix,name)
            ok=True
        except AssertionError:
            ok=False
        bad = []
        maxv = 0
        for i,key,u,a in active:
            x = a.float()
            maxv = max(maxv,float(x.nan_to_num(0.,0.,0.).max()))
            if not torch.isfinite(x).all():
                bad.append((i,key,u,[j for j,z in enumerate(torch.isfinite(x).tolist()) if not z]))
        row = dict(name=name,idx=num,ok=ok,bad=bad[:3],length=len(active),max=maxv)
        print(row)
        outputs.append(row)
        return ok
    for name,v,ix in variants(p["visual"],n["visual"],val):
        expired()
        if not trial(name,v,ix,ts,"all"):
            for j,t in enumerate(ts):
                trial(name,v,ix,[t],j)
    for t in traces:
        t.remove()
    save("summary.json",dict(inputs=parents(),layout="rest/13",index=39,id=r["id"],
                             vision=vstats,trials=outputs))


if __name__=="__main__":
    main()
