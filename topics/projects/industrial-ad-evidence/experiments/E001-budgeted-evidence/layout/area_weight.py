"""C07. Separate multiplicity from relative allocation within the visual keys.

Each read is B1. In the mass-preserving arms the change in the attention
normalizer is removed per head and query relative to that arm's own Q and K.
Original and counterfactual states can diverge in subsequent layers.
"""
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    apply_multimodal_rotary_pos_emb, repeat_kv)
from common import OUT, expired, save, paired, parent_file, read_jsonl, sha
from engine import Engine
from evidence.verify import groups
from layout.duplicate import mask, projected
from roles.data import load_rgb
from scorecard import parents, read


def weights(ix,hot,seed):
    """One unit per source grid cell, equal tie splitting in Euclidean distance."""
    indices=np.asarray(ix,dtype=int)
    assert len(indices)==49 and len(set(ix))==49
    coords=np.indices((14,14)).reshape(2,-1).T
    d=((coords[:,None]-coords[indices][None])**2).sum(-1)
    m=d==d.min(-1,keepdims=True)
    area=(m/m.sum(1,keepdims=True)).sum(0)
    assert abs(area.sum()-196)<1e-8 and area.min()>=1
    rng=np.random.default_rng(int(sha(("C07/"+seed).encode())[:12],16))
    roi=np.isin(indices,hot)
    assert roi.sum()==4
    up=np.where(roi,4.,1.)
    return dict(zero=np.ones(49),mass=np.full(49,4.),area=area,
                normalized=area/4.,shuffle=rng.permutation(area)/4.,
                roi=up/up.mean(),placebo=rng.permutation(up)/up.mean(),
                inverse=(1/area)/np.mean(1/area))


def supplement(q,k,pre,bias,base,region="keep"):
    """Compute a per-query visual-key bias, omitting future keys from both sums."""
    n=len(bias)
    length=q.shape[-2]
    keys=k[:,:,pre:pre+n,:]
    logits=(q[:,:,pre:,:].float()@keys.float().transpose(-1,-2))/(q.shape[-1]**.5)
    allowed=base[:,:,pre:,pre:pre+n]==0
    logits=logits.masked_fill(~allowed,-torch.inf)
    ordinary=torch.logsumexp(logits,-1,keepdim=True)
    offset=ordinary-torch.logsumexp(logits+bias,-1,keepdim=True)
    change=(bias+offset).masked_fill(~allowed,0.)
    if region=="keepSuffix":
        change[:,:,:n]=0.
    elif region=="keepVisual":
        change[:,:,n:]=0.
    elif region.startswith("keepGroups/"):
        # C09. Four contiguous groups relative to the first post-image token.
        _,selected,words=region.split("/")
        selected,words=int(selected),int(words)
        stop=length-pre
        bounds=(n,n+1,n+1+words,stop-1,stop)
        assert 0<=selected<16 and all(a<b for a,b in zip(bounds,bounds[1:]))
        change[:,:,:n]=0.
        for i,(a,b) in enumerate(zip(bounds,bounds[1:])):
            if not (selected>>i)&1:
                change[:,:,a:b]=0.
    else:
        assert region=="keep"
    # Aligned backing stride to match the explicit-mask SDPA implementation.
    shape=(*q.shape[:2],length,8*((length+7)//8))
    data=torch.empty(shape,dtype=q.dtype,device=q.device)[...,:length]
    data.copy_(base)
    adjusted=change.to(data.dtype)
    data[:,:,pre:,pre:pre+n]+=adjusted
    discrepancy=(torch.logsumexp(logits+adjusted.float(),-1,keepdim=True)-ordinary).abs()
    return data,discrepancy.max()


def step(layer,x,trig,base,pre,bias,region="keep"):
    mod=layer.self_attn
    hidden=layer.input_layernorm(x)
    length=x.size(1)
    def heads(w):
        return w(hidden).view(1,length,-1,mod.head_dim).transpose(1,2)
    q,k,v=[heads(w) for w in (mod.q_proj,mod.k_proj,mod.v_proj)]
    q,k=apply_multimodal_rotary_pos_emb(q,k,*trig,mod.rope_scaling["mrope_section"])
    k,v=[repeat_kv(t,mod.num_key_value_groups) for t in (k,v)]
    custom,error=supplement(q,k,pre,bias,base,region)
    att=F.scaled_dot_product_attention(q.contiguous(),k.contiguous(),v.contiguous(),attn_mask=custom,
                                      dropout_p=0.,is_causal=False)
    y=x+mod.o_proj(att.transpose(1,2).contiguous().view(1,length,mod.hidden_size))
    return y+layer.mlp(layer.post_attention_layernorm(y)),error


def run(e,info,ix,weight,region,content=None):
    take=torch.tensor(ix,device=e.device)
    rows=info["visual"] if content is None else content
    data=e.assemble(info,rows[take],take)
    pos=data["position_ids"]
    x=data["inputs_embeds"]
    trig=e.lm.rotary_emb(x,pos)
    pre=info["prefix"]
    base=mask(pre,len(ix),info["text"],"plain",e.device,x.dtype)
    w=torch.tensor(np.log(weight),device=e.device,dtype=torch.float32)
    if not region.startswith("keep"):
        begin=pre+len(ix) if region=="suffix" else pre
        finish=pre+len(ix) if region=="visual" else x.shape[1]
        ix0=base[:,:,begin:finish,pre:pre+len(ix)]
        ix0.add_(torch.where(ix0==0,w.to(x.dtype),0.))
    errors=[]
    for layer in e.lm.layers:
        if region.startswith("keep"):
            x,error=step(layer,x,trig,base,pre,w,region)
            errors.append(error)
        else:
            x=layer(x,attention_mask=base,position_ids=pos,use_cache=False,position_embeddings=trig)[0]
    y=e.lm.norm(x)
    val=projected(e,y,False)
    err=float(torch.stack(errors).amax()) if errors else 0.
    assert torch.isfinite(y).all() and err<.003,err
    return val,err


ARMS=[
    ("zero","all"),("mass","all"),("mass","visual"),("mass","suffix"),
    ("area","all"),("normalized","all"),("shuffle","all"),
    ("roi","all"),("placebo","all"),("inverse","all"),
    ("zero","keep"),("normalized","keep"),("shuffle","keep"),
    ("roi","keep"),("placebo","keep")
]


@torch.inference_mode()
def main():
    smoke=sys.argv[1]=="probe"
    parent=parents()[0]
    cfg=read(parent,"design.json")
    p=cfg["product"]
    pred=read_jsonl(parent_file(parent,"predictions.jsonl"))
    rows,h,g,ref=groups(p)
    paired(pred,rows+h)
    e=Engine()
    sel=[0,15,16,len(rows)-1,len(rows)] if smoke else list(range(len(rows)+len(h)))
    save("design.json",dict(product=p,source=parent,arms=ARMS,probe=smoke,k=49,side=392,
        intervention="all/visual/suffix additive log bias, keep renormalizes over visible visual keys per head",
        controls="same hot positions and 45 spread positions for all interventions, uniform is separate"))
    maxerr=0.
    with (OUT/"predictions.jsonl").open("x") as f:
        for i in sel:
            expired()
            r=pred[i]
            image=load_rgb((rows+h)[i])
            info=e.prepare(image,392)
            hot=r["windows"]["hot"]
            ix=sorted(hot+r["spread"][:45])
            values=weights(ix,hot,r["id"])
            res={};error={}
            for key,region in ARMS:
                name=key+"."+region
                res[name],error[name]=run(e,info,ix,values[key],region)
            res["uniform"],_=run(e,info,cfg["uniform"],values["zero"],"all")
            assert res["zero.all"]["native"]==r["scores"]["hot@49"]
            assert res["uniform"]["native"]==r["scores"]["uniform"]
            assert res["zero.keep"]==res["zero.all"],(res["zero.keep"],res["zero.all"])
            maxerr=max(maxerr,max(error.values()))
            rec=dict(id=r["id"],role=r["role"],product=p,score=res,error=error,indices=ix,
                     hot=hot,area=values["area"].tolist())
            f.write(json.dumps(rec,allow_nan=False)+"\n")
            f.flush()
            if smoke or i%10==0:
                print(p,i,len(sel),maxerr)
    save("summary.json",dict(product=p,n=len(sel),probe=smoke,max_log_partition_error=maxerr,
                             peak_mib=torch.cuda.max_memory_allocated()/2**20,source=parent))


if __name__=="__main__":
    main()
