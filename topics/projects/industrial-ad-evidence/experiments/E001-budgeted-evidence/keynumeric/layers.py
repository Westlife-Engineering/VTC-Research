"""DINO72c2. Fixed inputs, projected K/V, high-precision comparisons."""
import numpy as np
import torch
import torch.nn.functional as F
from common import parent_file,expired,save
from contrast.score import P
from fastpixels import prepare,device_rgb,resize
from keynumeric.paths import qkv,ref,indices,layouts,attend,bias,L,H,ROUND,REST,LOG4
from reexpand.context_width import asymmetric
from reexpand.core import apply
from reexpand.cross_times import keys
from reexpand.folds import data
from reexpand.propose import Tap
from reexpand.stage import early_values
from reexpand.streamline import contract
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small

VAR=("next","exact","pad","quad","order","raw")
COMPARE=(("next","exact"),("exact","pad"),("pad","quad"),("quad","order"),("quad","raw"),
         ("next","raw"),("exact","raw"))


def delta(a,b):
    d=(a.double()-b.double()).abs()
    return dict(mean=float(d.mean()),maximum=float(d.max()),rms=float(d.square().mean().sqrt()),
                fraction=float((a!=b).float().mean()))


def layer_test(layer,z,saved,w,label,out):
    idx,order=indices(z.device)
    k0=keys(z,saved,w,"L")
    k1=keys(z,saved,w,"R")
    assert torch.equal(k1,k0.index_select(1,idx))
    q,k,v=qkv(layer,z,k0)
    rr=qkv(layer,z,k1)
    split=layouts(q,k,v,"raw",idx,order)[:3]
    assert layer.attention.attention.scaling==.125
    for key,a,b in zip(("Q","K","V"),rr,split,strict=True):
        out.append(dict(**label,dtype="half",test="projection."+key,backend=-1,**delta(a,b)))
    expected=ref(*layouts(q.double(),k.double(),v.double(),"clean",idx,order))
    for dtype in (torch.double,torch.float,torch.half):
        results={};kernels={}
        for name in VAR:
            inputs=layouts(q.to(dtype),k.to(dtype),v.to(dtype),name,idx,order)
            if dtype==torch.double:
                value=ref(*inputs)
                backend=-1
            else:
                value=attend(*inputs)
                backend=int(torch._fused_sdp_choice(*inputs,dropout_p=0.,is_causal=False,scale=.125))
            assert value.isfinite().all()
            results[name]=value
            kernels[name]=backend
            out.append(dict(**label,dtype=str(dtype),test=name,backend=backend,**delta(value,expected)))
        for left,right in COMPARE:
            out.append(dict(**label,dtype=str(dtype),test=left+"-"+right,backend=-1,
                            **delta(results[left],results[right])))
        if dtype==torch.double:
            torch.testing.assert_close(expected,results["raw"],atol=5.e-12,rtol=1.e-12)
            torch.testing.assert_close(results["raw"],results["order"],atol=5.e-12,rtol=1.e-12)


def sample(t,im,early,gold,wanted):
    x=apply(t.network,t.network.embeddings(t.normalize(resize(device_rgb(im),784))),0,3)
    h=F.normalize(t.tap(x,784).float(),dim=-1)
    score=torch.bmm(h,early.transpose(1,2)).view(784,4,8,4)
    rank=(1-score.amax((2,3))).amax(1).argsort(stable=True,descending=True)
    np.testing.assert_array_equal(rank.cpu().numpy(),np.argsort(-gold[wanted],kind="stable"))
    cells=torch.arange(3136,device=x.device).view(28,2,28,2).transpose(1,2).reshape(784,4)
    idx=cells.index_select(0,rank).flatten()
    return torch.cat((x[:,:1],x[:,1:].index_select(1,idx)),1)


@torch.inference_mode()
def main():
    job=parents()[0]
    cfg=read(job)
    assert cfg["fold"]==0 and not cfg["probe"]
    prepare(784)
    t=Small(cfg["asset"])
    tap=Tap(t,3)
    out=[]
    for p in P:
        rows,_,_,refs=data(cfg["pool"],p,0)
        early=early_values(tap,[device_rgb(load_rgb(r)) for r in refs])
        with np.load(parent_file(cfg["source"],p+".npz")) as f:
            gold=f["aligned"]
        for i in (0,16):
            expired()
            x=sample(t,load_rgb(rows[i]),early,gold,i)
            for w in (L,H):
                z,saved=contract(x,784,w)
                for j in range(3,8):
                    block=t.network.encoder.layer[j]
                    if j in (3,7):
                        label=dict(product=p,sample=i,q=w,layer=j+1)
                        layer_test(block,z,saved,w,label,out)
                    if j<7:
                        z=asymmetric(block,z,keys(z,saved,w,"L"),bias("next",z.device,z.dtype)*0.)
        print(p,len(out),flush=True)
    table("fixed_inputs.csv",out)
    keys0=list(dict.fromkeys((v["dtype"],v["test"]) for v in out))
    sums=[]
    for precision,test in keys0:
        vals=[r for r in out if r["dtype"]==precision and r["test"]==test]
        assert len(vals)==48
        backends=sorted(set(v["backend"] for v in vals))
        sums.append(dict(dtype=precision,test=test,n=len(vals),backend="/".join(map(str,backends)),
            maximum=max(v["maximum"] for v in vals),**{key:np.mean([v[key] for v in vals]) for key in ("mean","fraction","rms")}))
    table("layers.csv",sums)
    save("summary.json",dict(job=job,inputs=48,rounded=ROUND,repair=REST,actual=LOG4,peak_mib=torch.cuda.max_memory_allocated()/2**20,
       backend_codes={k:int(getattr(torch.nn.attention.SDPBackend,k)) for k in ("MATH","FLASH_ATTENTION","EFFICIENT_ATTENTION","CUDNN_ATTENTION")},
       note="Full FP64 dot, softmax, value product on identical FP16 projected tensors. SDPA chooser for single and half. Ordered layouts."))


if __name__=="__main__":
    main()
