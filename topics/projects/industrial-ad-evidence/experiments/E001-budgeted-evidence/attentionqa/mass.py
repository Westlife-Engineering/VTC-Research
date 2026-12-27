"""MQ01. Manipulate only visual-key multiplicity, keeping the uncompressed text coordinates."""
import json
import math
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
from stageqa.stages import average,broadcast

ARMS = ("full","mean","repeat","raster","discount","post","visual","both","half")


def group_indices(device):
    ids = torch.arange(196,device=device)
    return ids.reshape(7,2,7,2).transpose(1,2).reshape(49,4)


def representation(v,arm):
    idx = group_indices(v.device)
    anchor = idx[:,0]
    m = average(v,idx)
    ids = torch.arange(196,device=v.device)
    if arm=="full":
        return v,ids
    if arm in ("repeat","discount"):
        return m.repeat_interleave(4,dim=0),anchor.repeat_interleave(4)
    if arm=="raster":
        return broadcast(m,idx),ids
    assert arm in ("mean","post","visual","both","half")
    return m,anchor


def bias(mode,prefix,k,pad,dtype):
    # Rows with right-padding are never scored. Fully masked keys remain masked.
    b,n = pad.shape
    idx = torch.arange(n,device=pad.device)
    q,key = idx[:,None],idx[None,:]
    vis = (key>=prefix)&(key<prefix+k)
    qvis = (q>=prefix)&(q<prefix+k)
    post = q>=prefix+k
    weights = torch.zeros((n,n),device=pad.device,dtype=torch.float32)
    if mode=="discount":
        assert k==196
        start = prefix+((key-prefix)//4)*4
        copies = (q-start+1).clamp(1,4)
        weights = torch.where(vis,-copies.float().log(),weights)
    elif mode in ("post","visual","both","half"):
        assert k==49
        rows = post if mode=="post" else qvis if mode=="visual" else (post|qvis)
        weights.masked_fill_(rows&vis,math.log(2 if mode=="half" else 4))
    else:
        assert mode in ("full","mean","repeat","raster")
    blocked = (key>q)[None] | ~pad.bool()[:,None,:]
    storage = torch.empty((b,1,n,((n+7)//8)*8),device=pad.device,dtype=dtype)
    out = storage[:,:,:,:n]
    out.copy_(weights[None,None])
    out.masked_fill_(blocked[:,None],torch.finfo(dtype).min)
    return out


def combine(e,ts,v,ix):
    b,k = len(ts),len(ix)
    n = k+max(t["text"] for t in ts)
    prefix, = {t["prefix"] for t in ts}
    mask = ix.new_zeros((b,n))
    inputs = v.new_zeros((b,n,e.width))
    pos = ix.new_zeros((3,b,n))
    for i,t in enumerate(ts):
        d = e.assemble(t,v,ix)
        m = k+t["text"]
        inputs[i,:m] = d["inputs_embeds"][0]
        mask[i,:m] = 1
        pos[:,i,:m] = d["position_ids"][:,0]
        assert torch.equal(pos[:,i,m-1],t["pos"][:,0,-1])
    return prefix,mask,dict(inputs_embeds=inputs,position_ids=pos,use_cache=False)


def score(e,reader,data,attention,pad):
    result = e.lm(**data,attention_mask=attention).last_hidden_state
    i = torch.arange(len(pad),device=result.device)
    hidden = result[i,(pad.sum(-1)-1).to(result.device)]
    y = e.model.lm_head(hidden.to(reader.head)).float()
    assert y.isfinite().all()
    return dict(pair=y[:,reader.letter].tolist(),top=y.argmax(-1).tolist(),
                mass=y.softmax(-1)[:,reader.letter].sum(-1).tolist())


def examine(e,reader,ts,visual,validate):
    out,check = {},{}
    for a in ARMS:
        v,ix = representation(visual,a)
        pre,pad,data = combine(e,ts,v,ix)
        attn = bias(a,pre,len(ix),pad,v.dtype)
        result = score(e,reader,data,attn,pad)
        if validate and a in ("full","mean","repeat"):
            native = score(e,reader,data,pad,pad)
            s,t = torch.tensor(result["pair"]),torch.tensor(native["pair"])
            same = sum(x==y for x,y in zip(native["top"],result["top"],strict=True))
            check[a] = dict(n=len(ts),top=same,maxpair=float((s-t).abs().max()))
            assert check[a]["maxpair"]<0.125
        out[a] = dict(k=len(ix),selected=ix.tolist(),content=tensor_hash(v),
                      position=tensor_hash(data["position_ids"]),**result)
    for a in ("post","visual","both","half"):
        for key in ("content","position","k","selected"):
            assert out[a][key]==out["mean"][key]
    for key in ("content","position","k","selected"):
        assert out["discount"][key]==out["repeat"][key]
    return out,check


@torch.inference_mode()
def main():
    model,part,src = sys.argv[1:]
    assert model in ("3B","7B")
    group = [r for r in panel(parents()[0],part,src) if r["status"]=="abnormal"]
    e = Engine() if model=="3B" else Sharded(read(parents()[1])["source"])
    reader = Answer(e)
    checks = []
    begin = time.monotonic()
    with (OUT/"mass.jsonl").open("x") as f:
        for i,r in enumerate(group):
            expired()
            im,p,n,z = prepare(e,r)
            ts = [template(e,p,im,q["prompt"],i==0) for q in r["questions"]]
            g = dict(id=r["id"],image=r["sha256"],normal=r["reference_sha256"],
                     template=[t["template"] for t in ts],questions=[q["id"] for q in r["questions"]])
            for name,ref in (("query",p),("reference",n)):
                g[name],audit = examine(e,reader,ts,ref["visual"],i==0)
                if audit:
                    checks.append(dict(source=name,results=audit))
            print(json.dumps(g,separators=(",",":"),allow_nan=False),file=f,flush=True)
            print(i+1,len(group),round(time.monotonic()-begin,2))
    save("summary.json",dict(model=model,panel=parents()[0],inputs=parents(),part=part,src=src,n=len(group),
                             arms=list(ARMS),checks=checks,tokens=reader.ids,side=392,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
