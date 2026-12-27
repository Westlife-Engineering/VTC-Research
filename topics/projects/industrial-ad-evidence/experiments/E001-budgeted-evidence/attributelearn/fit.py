"""PF01. Fit on four OF development products only, reading no held photographs or held answers."""
import json
import sys
import time

import torch
from PIL import Image
from torch.nn import functional as F

from amend.design import LETTERS,questions
from attentionqa.mass import representation
from attributelearn.design import KEYS_FIT,LOSSES,SEED,objective,partition,schedule
from attributelearn.geometry import SPLITS
from common import OUT,expired,save,sha
from engine import tensor_hash
from fruitqa.read import setup,templates
from learnmerge.pooling import Fusion,from_state
from multitask.panel import rgb
from multitask.precision import recover
from scorecard import parents,table


@torch.inference_mode()
def content(e,row,receipt,keys,verify):
    im = rgb(row).resize((392,392),Image.Resampling.BICUBIC)
    p = e.prepare(im,392,taps=(16,))
    p["repair"] = recover(e,p)
    text = questions(row["category"])
    ts = templates(e,p,im,[text[k] for k in keys],True,LETTERS,verify)
    assert all(t["template"]==receipt["template"][k] for k,t in zip(keys,ts,strict=True))
    v = p["visual"]
    y,idx = representation(v,"mean")
    assert tensor_hash(v)==receipt["full"] and tensor_hash(y)==receipt["mean"]
    assert idx.tolist()==receipt["ids"] and torch.isfinite(v).all()
    return p,dict(zip(keys,ts,strict=True)),y,idx


@torch.no_grad()
def prepare(e,op,data,by,checks):
    photos,ts,source = {},{},[]
    for q in data:
        expired()
        t,c = q["ticket"],q["category"]
        rec = by[t]
        p,qs,base,idx = content(e,q,checks[t],KEYS_FIT,c not in ts)
        v = p["visual"].clone()
        assert not torch.is_inference(v)
        y,ix = op(v)
        assert torch.equal(y,base) and torch.equal(ix,idx)
        photos[c,rec["code"],rec["rep"]] = v
        if c not in ts:
            ts[c] = {k:{name:u.clone() if torch.is_tensor(u) else u for name,u in a.items()}
                     for k,a in qs.items()}
        assert all(torch.equal(ts[c][k]["ids"],u["ids"]) and torch.equal(ts[c][k]["pos"],u["pos"])
                   for k,u in qs.items())
        source.append(dict(**rec,visual=checks[t]["full"],mean=checks[t]["mean"],repair=p["repair"]))
    assert len(photos)==len(source)==48
    save("inputs.json",source)
    return photos,ts


def gap(e,weight,t,v,reverse,op):
    b,n,d = v.shape
    assert n==196 and d==e.width
    y,idx = (v,torch.arange(n,device=v.device)) if op is None else op(v)
    k = len(idx)
    assert k==(196 if op is None else 49)
    pos,pre = t["pos"],t["prefix"]
    coords = torch.cat((pos[:,:,:pre],pos[:,:,pre:pre+n].index_select(2,idx),pos[:,:,pre+n:]),2)
    x = torch.cat((t["before"].expand(b,-1,-1),y,t["after"].expand(b,-1,-1)),1)
    pad = torch.ones(x.shape[:2],device=v.device,dtype=torch.long)
    h = e.lm(inputs_embeds=x,position_ids=coords.expand(-1,b,-1),attention_mask=pad,
             use_cache=False).last_hidden_state[:,-1]
    z = F.linear(h,weight).float()
    assert z.shape==(b,2) and torch.isfinite(z).all()
    return (z[:,0]-z[:,1])*(1-2*reverse)


def main():
    model,f,loss,mode = sys.argv[1:]
    fold = int(f)
    ids = parents()
    assert model=="3B" and loss in LOSSES and mode in ("smoke","fit")
    train,data,by,checks = partition(ids,model,fold,True)
    start = time.monotonic()
    e,rd = setup(model,ids,LETTERS)
    e.model.requires_grad_(False)
    assert not e.model.training and not any(p.requires_grad for p in e.model.parameters())
    torch.manual_seed(SEED)
    op = Fusion().to(e.device)
    assert sum(p.numel() for p in op.parameters())==170
    weight = e.model.lm_head.weight.index_select(0,rd.letter[:2])
    photos,ts = prepare(e,op,data,by,checks)
    seq = schedule(fold)
    if mode=="smoke":
        seq = seq[:2]
    optim = torch.optim.AdamW(op.parameters(),lr=.008,weight_decay=.001)
    curve = []
    for i,(epoch,c,field,j,group,rows) in enumerate(seq):
        expired()
        assert c in train
        x = torch.stack([photos[c,code,r] for code,r in rows])
        t = ts[c][field+str(j)]
        with torch.no_grad():
            ref = gap(e,weight,t,x,j,None).reshape(2,2) if loss=="teacher" or mode=="smoke" else None
        optim.zero_grad(set_to_none=True)
        pred = gap(e,weight,t,x,j,op).reshape(2,2)
        value = objective(pred,loss,ref)
        assert torch.isfinite(value)
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(op.parameters(),1,error_if_nonfinite=True)
        assert all(p.grad is not None for p in op.parameters())
        optim.step()
        curve.append(dict(step=i,epoch=epoch,category=c,field=field,order=j,group=group,
            loss=value.item(),grad=norm.item(),gap=(pred[0]-pred[1]).mean().item()/2,
            offset=pred.mean().item(),unasked=(pred[:,0]-pred[:,1]).abs().mean().item()))
        if not i%16:
            print(i,c,field,round(value.item(),6),round(norm.item(),6),torch.cuda.max_memory_allocated(),
                  round(time.monotonic()-start,2),flush=True)
    table("train.csv",curve)
    save("weights.json",{k:t.tolist() for k,t in op.state_dict().items()})
    reloaded = from_state(json.loads((OUT/"weights.json").read_bytes()),e.device)
    with torch.no_grad():
        y = op(x)[0]
        assert torch.equal(y,reloaded(x)[0]) and torch.isfinite(y).all()
        assert not torch.equal(y[0],representation(x[0],"mean")[0])
    assert all(p.grad is None for p in e.model.parameters())
    save("summary.json",dict(inputs=ids,model=model,fold=fold,seed=SEED,loss=loss,mode=mode,train=train,
        omitted=SPLITS[fold],n=len(data),fit=KEYS_FIT,templates={c:{k:u["template"] for k,u in m.items()}
        for c,m in ts.items()},sequence=seq,steps=len(seq),parameters=170,peak=torch.cuda.max_memory_allocated(),
        weight_sha=sha((OUT/"weights.json").read_bytes()),input_sha=sha((OUT/"inputs.json").read_bytes()),
        initial_mean=True,reloaded=True,letters=rd.ids))


if __name__=="__main__":
    main()
