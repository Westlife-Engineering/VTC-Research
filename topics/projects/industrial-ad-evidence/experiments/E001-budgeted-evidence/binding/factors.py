"""MB04. Separate main and interaction components of a complete 2x2 visual tensor panel."""
import json
import sys

import torch

from binding.panel import CS, base, centers, edit, layouts, questions, rows
from binding.reader import Reader
from common import OUT, expired, save, sha
from contrast.language import Sharded
from engine import Engine, tensor_hash
from scorecard import parents, read


def factor(views):
    assert views.shape[0]==4 and tuple(CS)==((1,1),(1,-1),(-1,1),(-1,-1))
    x = views.float()
    mu = x.mean(0)
    l = (x[0]+x[1]-x[2]-x[3])/4
    r = (x[0]-x[1]+x[2]-x[3])/4
    inter = (x[0]-x[1]-x[2]+x[3])/4
    return mu,l,r,inter


def exact_panel(v):
    # Shared dyadic step per scalar across four images. All integer sums are
    # smaller than 2048, so FP16 stores the additive panel without rounding.
    x = torch.stack(factor(v))
    amplitude = x.abs().sum(0)
    step = (torch.ceil(torch.log2(amplitude.clamp_min(2.**-14)))-10).exp2()
    u,a,b,h = (x/step).round()
    def render(z):
        assert float(z.abs().max())<2048
        w = z*step
        assert torch.equal(w,w.half().float())
        return w.half()
    main = torch.stack([render(u+c*a+s*b) for c,s in CS])
    quant = torch.stack([render(u+c*a+s*b+c*s*h) for c,s in CS])
    f0,f1,f2,f3 = main.double().unbind()
    assert torch.equal(f0+f3,f1+f2)
    return quant,main


def interventions(v,exact=False):
    mu,l,r,inter = factor(v)
    main = torch.stack([mu+c*l+s*r for c,s in CS])
    pair = torch.stack([mu+c*s*inter for c,s in CS])
    rev = torch.stack([mu+c*l+s*r-c*s*inter for c,s in CS])
    rebuilt = torch.stack([mu+c*l+s*r+c*s*inter for c,s in CS])
    delta = float((rebuilt-v.float()).abs().max())
    assert delta<.001
    assert torch.equal(pair[0],pair[3]) and torch.equal(pair[1],pair[2])
    shift = (v.float()-mu).square().sum()/4
    detail = dict(delta=delta,energy=float(shift),**{key:float(x.square().sum()/shift) for key,x in
                                                    zip(("main_c","main_s","interaction"),(l,r,inter))})
    assert abs(sum(detail[k] for k in ("main_c","main_s","interaction"))-1)<1e-5
    if exact:
        quant,exact_main = exact_panel(v)
        detail.update(exact_zero=True,max_control_error=float((v.float()-quant.float()).abs().max()),
                      max_main_error=float((main-exact_main.float()).abs().max()))
        return dict(original=v,quant=quant,exact=exact_main),detail
    return dict(original=v,add=main.half(),inter=pair.half(),neg=rev.half()),detail


@torch.inference_mode()
def main():
    model,prods,start,stop,sizes = sys.argv[1:6]
    exact = sys.argv[6:]==["exact"]
    assert not sys.argv[6:] or exact
    assert model in ("3B","7B")
    e = Engine() if model=="3B" else Sharded(read(parents()[0])["source"])
    reader = Reader(e,questions())
    names = list(map(int,prods))
    n = 0
    with (OUT/"predictions.jsonl").open("x") as f, (OUT/"variation.jsonl").open("x") as d:
        for r in rows(names,int(start),int(stop)):
            xy = centers(r)
            rgb = base(r)
            lay = layouts(xy)
            for size in sizes.split(","):
                expired()
                ims = [edit(rgb,xy,size,c,s) for c,s in CS]
                panel = [reader.prepare(im) for im in ims]
                ans = [{} for _ in CS]
                modes = ("full","both") if exact else ("full","both","neither")
                for mode in modes:
                    ix = torch.as_tensor(lay[mode],device=e.device)
                    views = torch.stack([p["visual"][ix] for p in panel])
                    interventions_, detail = interventions(views,exact)
                    print(json.dumps(dict(id=r["id"],product=r["product"],mode=mode,size=size,**detail)),file=d)
                    for kind,v in interventions_.items():
                        key = mode if kind=="original" else mode+"."+kind
                        for i,p in enumerate(panel):
                            if kind=="inter" and i>=2:
                                ans[i][key] = ans[3-i][key]
                            else:
                                ans[i][key] = reader.answer(mode,v[i],ix,p)
                digest = sha(rgb.tobytes())
                for (c,s),im,a in zip(CS,ims,ans,strict=True):
                    row = dict(id=r["id"],product=r["product"],group=r["group"],xy=xy,c=c,s=s,size=size,
                               rgb=sha(im.tobytes()),clean=digest,arms=a)
                    print(json.dumps(row,allow_nan=False,separators=(",",":")),file=f,flush=True)
                    n += 1
                print(model,r["product"],size,n,reader.calls)
    save("summary.json",dict(input=parents(),model=model,lock=e.lock,qs=reader.qs,tokens=reader.tokens,
                             counts="calls includes exact duplicate reuse within interaction",text=reader.text,
                             names=names,start=int(start),stop=int(stop),sizes=sizes.split(","),count=n,
                             exact=exact,calls=n*(6 if exact else 12),physical_batches=reader.calls,checks=reader.checks))


if __name__=="__main__":
    main()
