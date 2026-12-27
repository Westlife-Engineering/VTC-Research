"""Only row length is changed. All outputs keep the original FP16 interface."""
import torch

ARMS=('mean','b32','m_len_b','b_len_m','m_global_b','b_global_m','m_wrong_b','b_wrong_m','b_double')

def length(x):
    return x.float().norm(dim=-1,keepdim=True)

def displaced(device):
    return torch.arange(49,device=device).view(7,7).roll((3,3),dims=(0,1)).flatten()

def geometry(m,b):
    assert m.shape==b.shape and m.shape[0]==49 and m.dtype==b.dtype==torch.float16
    lm,lb=length(m),length(b)
    assert torch.isfinite(lm).all() and torch.isfinite(lb).all() and lm.min()>0 and lb.min()>0
    idx=displaced(m.device)
    assert idx.unique().numel()==49 and not (idx==torch.arange(49,device=m.device)).any()
    ratio=lb/lm
    raw={'mean':m,'b32':b}
    stats={}
    for prefix,x,y,lx,ly in [('m',m,'b',lm,lb),('b',b,'m',lb,lm)]:
        target={'len_'+y:ly,'global_'+y:lx*(ly.norm()/lx.norm()),'wrong_'+y:ly[idx]}
        if prefix=='b':target['double']=lx*2
        for kind,l in target.items():
            name=prefix+'_'+kind
            v=(x.float()*(l/lx)).half()
            assert torch.isfinite(v).all()
            if kind=='double': assert torch.equal(v,x*2)
            err=(length(v)/l-1).abs()
            direction=(v.float()/length(v)-x.float()/lx).norm(dim=-1)
            stats[name]=dict(norm_error=float(err.max()),dir_error=float(direction.max()),
                scale=float(length(v).norm()/lx.norm()))
            assert err.max()<.001 and direction.max()<.001
            raw[name]=v
    meta=dict(ratio=float(lb.norm()/lm.norm()),row_lo=float(ratio.min()),row_hi=float(ratio.max()),
        row_avg=float(ratio.mean()),row_sd=float(ratio.std(unbiased=False)),cos=float(torch.nn.functional.cosine_similarity(m.float(),b.float()).mean()),
        displace_m=float((lm[idx]-lm).norm()/lm.norm()),displace_b=float((lb[idx]-lb).norm()/lb.norm()),
        len_m=lm.flatten().tolist(),len_b=lb.flatten().tolist(),check=stats)
    return {k:raw[k] for k in ARMS},meta
