"""Pinpoint the first nonfinite layer for a recorded normal-reference failure."""
import torch
from PIL import Image
from engine import Engine
from common import save
from multitask.panel import panel, rgb
from scorecard import parents,read


def summary(y):
    a = y.abs().amax().item()
    ok = torch.isfinite(y)
    return dict(finite=bool(ok.all()),peak=a if bool(ok.all()) else float(y[ok].abs().max()),bad=int((~ok).sum()))


@torch.inference_mode()
def main():
    row = panel(parents()[0],"rest","13")[39]
    assert row["id"] == read(parents()[1])["id"]
    e = Engine()
    image = rgb(row,True).resize((392,392),Image.Resampling.BICUBIC)
    trace = []
    handles = []
    def hook(name,module):
        def report(m,args,y):
            stats = summary(y)
            trace.append({"module":name,**stats})
            if not stats["finite"] or stats["peak"]>10000:
                print(name,stats)
        handles.append(module.register_forward_hook(report))
    for i,b in enumerate(e.vi.blocks,1):
        for k,a in (("attention",b.attn),("n2",b.norm2),("gate",b.mlp.gate_proj),("up",b.mlp.up_proj),
                    ("mlp",b.mlp),("out",b)):
            hook(f"{i}.{k}",a)
        def watch(m,args,i=i):
            name=f"{i}.gate*up"
            stat=summary(args[0])
            trace.append({"module":name,**stat})
            if not stat["finite"] or stat["peak"]>10000:
                print(name,stat)
        handles.append(b.mlp.down_proj.register_forward_pre_hook(watch))
    for s,b in (("ln",e.vi.merger.ln_q),("first",e.vi.merger.mlp[0]),("last",e.vi.merger.mlp[2])):
        hook("merger."+s,b)
    p=e.prepare(image,392)
    for h in handles:
        h.remove()
    bad = torch.where(~torch.isfinite(p["visual"]).all(-1))[0].tolist()
    assert len(bad)==1
    save("layers.json",trace)
    save("summary.json",dict(inputs=parents(),first=next(t for t in trace if not t["finite"]),bad_rows=bad))


if __name__=="__main__":
    main()
