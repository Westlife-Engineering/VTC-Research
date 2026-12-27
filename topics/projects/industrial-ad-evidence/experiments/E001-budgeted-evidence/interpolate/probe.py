"""I01. Check channel and feature alignment of 3B/7B *visual prefixes*.

No change to on-disk checkpoints, language model, training or image processor.
Interpolate FP16 deployment values using FP32 arithmetic and one final cast.
"""
import torch
import torch.nn.functional as F
from common import expired,save
from contrast.score import P
from contrast.standalone import VisualOnly
from engine import tensor_hash
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import parents,read,table
from vision import prefix

TAPS=(8,12,16,18,20,23,24,32)


def prefix_params(e):
    return {k:v for k,v in e.vi.state_dict().items() if not k.startswith("merger.")}


def alpha_at(layer,alpha):
    if isinstance(alpha,str):
        # Only used in block splice follow-up.
        n,first,second=map(int,alpha.split("-"))
        depth=int(layer.split(".")[1])+1 if layer.startswith("blocks.") else 0
        return first if depth<=n else second
    return alpha


def mix(a,b,alpha):
    left,right=prefix_params(a),prefix_params(b)
    assert left.keys()==right.keys()=={k for k in a.vi.state_dict() if not k.startswith("merger.")}
    assert len(left)==385
    for k,x in left.items():
        y=right[k]
        assert x.shape==y.shape and x.dtype==y.dtype==torch.half
        t=alpha_at(k,alpha)
        assert 0<=t<=1
        x.copy_(torch.lerp(x.float(),y.float(),t))
    assert torch.equal(a.vi.rotary_pos_emb.inv_freq,b.vi.rotary_pos_emb.inv_freq)


def read_taps(e,rgb,side,taps=TAPS):
    state=prefix.start(e,rgb,side)
    return [prefix.advance(e,state,k).raster() for k in taps]


def unit(x):
    return F.normalize(x.float(),dim=-1)


def act_stats(a,b):
    x,y=[u.float().reshape(-1,u.shape[-1]) for u in (a,b)]
    cos=(unit(x)*unit(y)).sum(-1)
    length=x.norm(dim=-1)
    length_b=y.norm(dim=-1)
    hot=length>length.median()*10
    hot_b=length_b>length_b.median()*10
    aa,bb=[unit(u)-unit(u).mean(0) for u in (x,y)]
    left,right=aa@aa.T,bb@bb.T
    cka=(left*right).sum()/(left.norm()*right.norm())
    q=[length.median(),length_b.median(),length.max(),length_b.max(),cos.mean(),cos.median(),cka,
       hot.float().mean(),hot_b.float().mean(),(hot&hot_b).float().mean()]
    vals=torch.stack(q).tolist()
    return dict(zip("norm_a norm_b max_a max_b cos cos_median cka hot_a hot_b both_hot".split(),vals,strict=True))


@torch.inference_mode()
def main():
    source=read(parents()[0])["source"]
    a,b=[VisualOnly(source,name) for name in ("3B","7B")]
    layers=[];pair=[]
    params=prefix_params(b)
    for key,x in prefix_params(a).items():
        expired()
        y=params[key]
        x,y=x.float(),y.float()
        d=dict(key=key,n=x.numel(),cos=float(F.cosine_similarity(x.flatten(),y.flatten(),dim=0)),
               l2_diff=float((x-y).norm()),l2_a=float(x.norm()),l2_b=float(y.norm()))
        if x.ndim>=2:
            x,y=[unit(u.flatten(1)) for u in (x,y)]
            sim=x@y.T
            own=sim.diagonal()
            d.update(channels=len(x),mean_same=float(own.mean()),min_same=float(own.min()),
                     nearest=int((sim.argmax(1)==torch.arange(len(x),device=x.device)).sum()))
        layers.append(d)
    table("weights.csv",layers)
    save("design.json",dict(source=source,alpha=.5,precision="FP16 model values -> float32 lerp -> half",
        prefix_tensors=len(layers),products=P,ref="first extra per product",depths=TAPS))
    origin=[(p,load_rgb(groups(p)[3][0])) for p in P]
    mid=VisualOnly(source,"3B")
    mix(mid,b,0.)
    assert all(torch.equal(v,prefix_params(a)[k]) for k,v in prefix_params(mid).items())
    mix(mid,b,.5)
    for p,rgb in origin:
        for side in (392,672):
            expired()
            readings=[read_taps(e,rgb,side) for e in (a,mid,b)]
            for j,k in enumerate(TAPS):
                for first,second in ((0,2),(0,1),(1,2)):
                    pair.append(dict(product=p,side=side,depth=k,first=first/2,second=second/2,
                                     **act_stats(readings[first][j],readings[second][j])))
            del readings
    table("features.csv",pair)
    mix(mid,b,1.)
    assert all(torch.equal(v,params[k]) for k,v in prefix_params(mid).items())
    save("summary.json",dict(source=source,endpoints_equal=True,tensors=len(layers),
        numel=sum(r["n"] for r in layers),nearest=sum(r.get("nearest",0) for r in layers),
        rows=sum(r.get("channels",0) for r in layers),peak_mib=torch.cuda.max_memory_allocated()/2**20,
        n=6,feature_comparison="row cosine on corresponding normalized query patches, linear CKA after row normalization"))
    print(sum(r.get("nearest",0) for r in layers),sum(r.get("channels",0) for r in layers))


if __name__=="__main__":
    main()
