"""D72c2 continuation. Quantifying the growth of perturbations across layers."""
import copy
import numpy as np
import torch
import torch.nn.functional as F
from common import expired,parent_file,save
from contrast.score import P
from fastpixels import prepare,device_rgb
from keynumeric.layers import sample
from keynumeric.paths import qkv,attend,bias,indices,L,H
from reexpand.context_width import asymmetric
from reexpand.cross_times import keys
from reexpand.folds import data
from reexpand.propose import Tap
from reexpand.stage import early_values
from reexpand.streamline import contract,restore
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small

MODES=("half","sdpa32","suffix32")
PAIRS=(("next","raw"),("exact","raw"),("order","raw"),("wide","raw"),("next","exact"))


def attention32(layer,z,src,mask):
    q,k,v=qkv(layer,z,src)
    mask=mask.float() if mask is not None else None
    h=attend(q.float(),k.float(),v.float(),mask).transpose(1,2).contiguous()
    v=layer.attention.output(h.reshape(z.shape).to(z.dtype),layer.norm1(z))
    x=z+layer.drop_path(layer.layer_scale1(v))
    return x+layer.drop_path(layer.layer_scale2(layer.mlp(layer.norm2(x))))


def branch(layers,norm,z,saved,w,order,phase,mode,m):
    if mode=="suffix32":
        z=z.float()
        saved=tuple(v.float() for v in saved)
    op=attention32 if mode=="sdpa32" else asymmetric
    inactive=None if m in ("raw","order") else bias("next",z.device,z.dtype).zero_()
    active=None if m in ("raw","order","wide") else bias(m,z.device,z.dtype)
    snapshots={}
    for j,block in enumerate(layers,3):
        on=phase==int(j>=7)
        kind=("R" if m in ("raw","order") else "H" if m=="wide" else "L") if on else "L"
        src=keys(z,saved,w,kind)
        if on and m=="order":
            src=src.index_select(1,order)
        z=op(block,z,src,active if on else inactive)
        snapshots[str(j+1)]=z[:,1:].float()
    visible=norm(restore(z,[saved],w))[:,1:].float()
    snapshots["read"]=F.normalize(visible,dim=-1)
    return snapshots


def run_one(x,blocks,head,full,full_head,info,out):
    order=indices(x.device)[1]
    for w in (L,H):
        z,saved=contract(x,784,w)
        for phase in (0,1):
            for mode in MODES:
                a,b=(full,full_head) if mode=="suffix32" else (blocks,head)
                values={m:branch(a,b,z,saved,w,order,phase,mode,m) for m in ("raw","next","exact","order","wide")}
                for v,u in PAIRS:
                    for layer,r in values[v].items():
                        s=values[u][layer]
                        d=(r-s).abs()
                        l2=d.norm(dim=-1)
                        stats=torch.stack([d.mean(),d.amax(),l2.mean(),l2.amax(),(r!=s).float().mean()])
                        out.append((dict(**info,q=w,phase=phase,mode=mode,layer=layer,arm=v,ref=u),stats))


@torch.inference_mode()
def main():
    parent=parents()[0]
    cfg=read(parent)
    assert cfg["fold"]==0 and not cfg["probe"]
    prepare(784)
    t=Small(cfg["asset"])
    tap=Tap(t,3)
    layers=t.network.encoder.layer[3:11]
    full=copy.deepcopy(layers).float().eval()
    head=t.network.layernorm
    full_head=copy.deepcopy(head).float().eval()
    for x,y in zip(layers.parameters(),full.parameters(),strict=True):
        assert torch.equal(x.float(),y)
    rows=[]
    names=("mean","maximum","vector_mean","vector_max","fraction")
    for p in P:
        batch,_,_,refs=data(cfg["pool"],p,0)
        early=early_values(tap,[device_rgb(load_rgb(r)) for r in refs])
        with np.load(parent_file(cfg["source"],p+".npz")) as f:
            gold=f["aligned"]
        for i in (0,16):
            expired()
            x=sample(t,load_rgb(batch[i]),early,gold,i)
            out=[]
            run_one(x,layers,head,full,full_head,dict(product=p,sample=i),out)
            values=torch.stack([v for k,v in out]).cpu().numpy().astype(float)
            assert np.isfinite(values).all()
            for (k,_),v in zip(out,values,strict=True):
                rows.append(dict(**k,**dict(zip(names,v))))
        print(p,len(rows),flush=True)
    assert len(rows)==12*2*2*3*5*9
    table("trace_all.csv",rows)
    labels=("q","phase","mode","layer","arm","ref")
    groups={}
    for r in rows:
        key=tuple(r[k] for k in labels)
        groups.setdefault(key,[]).append(r)
    summaries=[]
    for key,data0 in groups.items():
        vals={k:(np.max if k.endswith("max") or k=="maximum" else np.mean)([s[k] for s in data0]) for k in names}
        assert len(data0)==12
        if key[1]==1 and key[3] in ("4","5","6","7"):
            assert vals["maximum"]==0
        summaries.append(dict(**dict(zip(labels,key)),n=12,**vals))
    table("trace.csv",summaries)
    save("summary.json",dict(job=parent,modes=MODES,inputs=12,peak_mib=torch.cuda.max_memory_allocated()/2**20,
        note="Identical post-B3 contract. Weights promoted from half. Read L2 after normalization, no score or pixel inference."))
if __name__=="__main__":
    main()
