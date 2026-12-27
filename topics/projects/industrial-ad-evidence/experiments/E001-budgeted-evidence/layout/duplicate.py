"""C06. How much score shift can be caused by repeated, position-identical visual rows?

Use only pinned HF modules. Do not patch classes. Check both native vs explicit
causal masks and full visible-multiplicity correction vs exact duplicate removal.
A high-precision audit promotes one decoder layer at a time. No timing claims.
"""
import argparse
import json
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel
from common import PRODUCTS,EXPAND,OUT,expired,paired,parent_file,product_rows,read_jsonl,save
from engine import Engine,TOKENS,answer
from layout.pilot import uniform
from roles.data import load_rgb
from scorecard import parents,read


def mask(pre,k,text,mode,device,dtype):
    """Queries and keys are in actual sequence order. Keep text and future mask fixed."""
    length=k+text
    idx=torch.arange(length,device=device)
    q=idx[:,None]
    key=idx[None,:]
    future=key>q
    real=(key>=pre)&(key<pre+k)
    seen_twice=real&(q>=(pre+2*((key-pre)//2)+1))
    if mode=="implicit":
        return None
    # The physical stride of the last axis' parent must also be 8-aligned for efficient SDPA.
    storage=torch.zeros((length,((length+7)//8)*8),dtype=dtype,device=device)
    a=storage[:,:length]
    if mode=="first":
        future=future | (real&((key-pre)%2==1))
    elif mode!="plain":
        assert k==144
        target=seen_twice
        if mode=="suffix":
            target=target&(q>=pre+k)
        elif mode=="visual":
            target=target&(q<pre+k)
        elif mode=="previous":
            target=target&(q>pre+2*((key-pre)//2)+1)
        elif mode=="current":
            target=target&(q==pre+2*((key-pre)//2)+1)
        else:
            assert mode=="complete"
        a.masked_fill_(target,-math.log(2))
    a.masked_fill_(future,torch.finfo(dtype).min)
    return a[None,None]


def rows(e,p,kind):
    anchors,groups=uniform(72,e.device)
    if kind=="single":
        ix=anchors
    elif kind=="replica":
        ix=anchors.repeat_interleave(2)
    elif kind=="extra":
        ix=torch.stack([anchors,groups[:,1]],dim=1).flatten()
        assert len(ix.unique())==144
    else:
        raise ValueError(kind)
    return e.assemble(p,p["visual"][ix],ix),len(ix)


def projected(e,x,fp):
    w=e.model.lm_head.weight
    high=(w[list(TOKENS)].float()@x[0,-1].float())
    score=float(high[0]-high[1])
    assert math.isfinite(score)
    return dict(head32=score,native=None if fp else answer(e.model.lm_head(x)[0,-1])["score"])


def play(e,p,kind,mode,fp=False,diagnostic=False):
    d,k=rows(e,p,kind)
    pos=d["position_ids"]
    x=d["inputs_embeds"].float() if fp else d["inputs_embeds"]
    bias=mask(p["prefix"],k,p["text"],mode,e.device,x.dtype)
    trig=e.lm.rotary_emb(x,pos)
    states={}
    for j,layer in enumerate(e.lm.layers,1):
        kwargs=dict(attention_mask=bias,position_ids=pos,use_cache=False,position_embeddings=trig)
        if fp:
            w={k:v.float() for k,v in layer.named_parameters()}
            x=torch.func.functional_call(layer,w,(x,),kwargs)[0]
            del w
        else:
            x=layer(x,**kwargs)[0]
        if diagnostic and j in (1,4,8,16,24,32,36):
            states[j]=x[0].float()
    if fp:
        norm=e.lm.norm
        x=torch.func.functional_call(norm,{"weight":norm.weight.float()},(x,))
    else:
        x=e.lm.norm(x)
    assert len(x[0])==k+p["text"] and torch.isfinite(x).all()
    return projected(e,x,fp),states


def inspect(e,p,fp):
    with sdpa_kernel([SDPBackend.MATH] if fp else [SDPBackend.EFFICIENT_ATTENTION,SDPBackend.MATH]):
        plain,state=play(e,p,"single","plain",fp,True)
        # Duplicate the canonical shorter hidden sequence at all visual slots for comparison.
        pre=p["prefix"]
        def expand(x):
            return torch.cat([x[:pre],x[pre:pre+72].repeat_interleave(2,0),x[pre+72:]])
        expected={k:expand(v) for k,v in state.items()}
        records={"single":plain}
        for mode in ("plain","complete","first"):
            z,actual=play(e,p,"replica",mode,fp,True)
            errs={k:float((expected[k]-v).norm()/expected[k].norm()) for k,v in actual.items()}
            records[mode]=dict(**z,delta=z["head32"]-plain["head32"],l2=errs,max_l2=max(errs.values()))
        if not fp:
            implicit=play(e,p,"single","implicit")[0]
            official=e.read(p,p["visual"][uniform(72,e.device)[0]],uniform(72,e.device)[0])["score"]
            assert official==implicit["native"]
            records["implicit"]=implicit
    return records


@torch.inference_mode()
def check(e):
    result=[]
    for prod in PRODUCTS:
        split=product_rows(prod)
        for row in (split["ref"][0],split["dev"][0]):
            expired()
            prep=e.prepare(load_rgb(row),672)
            ans=dict(id=row["id"],product=prod,fp16=inspect(e,prep,False),fp32=inspect(e,prep,True))
            result.append(ans)
            save("check.json",result)
            print(prod,[(k,ans[k]["complete"]["delta"],ans[k]["complete"]["max_l2"]) for k in ("fp16","fp32")])
    ok=all(abs(r["fp32"][m]["delta"])<.001 and r["fp32"][m]["max_l2"]<.001
           for r in result for m in ("complete","first"))
    save("summary.json",dict(regression_pass=ok,queries=len(result),limit=.001,
             fp16_max_head32=max(abs(r["fp16"]["complete"]["delta"]) for r in result),
             fp32_max_head32=max(abs(r["fp32"]["complete"]["delta"]) for r in result),
             fp32_max_l2=max(r["fp32"]["complete"]["max_l2"] for r in result),
             peak_mib=torch.cuda.max_memory_allocated()/2**20))


@torch.inference_mode()
def run(e,p):
    audit,layout=parents()[:2]
    assert read(audit)["regression_pass"]
    v=read(layout,f"scores-{p}-b16.json")
    index={i:j for j,i in enumerate(v["ids"])}
    split=product_rows(p,"manifest" if p in PRODUCTS else "extension")
    seq=split["ref"][:1]+split["fit"]+split["dev"]
    arms={"single":["implicit","plain"],"replica":["implicit","plain","complete","first",
         "previous","current","visual","suffix"],"extra":["plain","complete"]}
    save("design.json",dict(product=p,arms=arms,ids=[r["id"] for r in seq],source=layout,
                            grid=[24,24],repeat=2,correction="minus log(number causally visible in pair)"))
    with (OUT/"predictions.jsonl").open("x") as f:
        for j,r in enumerate(seq):
            expired()
            q=e.prepare(load_rgb(r),672)
            scores={a+"."+b:play(e,q,a,b)[0] for a,choices in arms.items() for b in choices}
            if j:
                assert scores["single.implicit"]["native"]==v["scores"]["uniform72"][index[r["id"]]]
            rec=dict(id=r["id"],role=r["role"],product=p,scores=scores)
            f.write(json.dumps(rec,allow_nan=False)+"\n")
            f.flush()
            if j%10==0:
                print(p,j,len(seq))
    save("summary.json",dict(product=p,queries=len(seq),arms=len(scores),
                              peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("product",choices=PRODUCTS+EXPAND+("check",))
    opt=ap.parse_args()
    if opt.product=="check":
        check(Engine())
    else:
        run(Engine(),opt.product)
