"""C8. Hold both margins of the language U-to-reference attention submatrix fixed."""
from contextlib import contextmanager

import torch

from . import lm as engine
from .inc_fuse import require

ARMS = ("a","i","s")
MEASURES = ("mass","old_concentration","new_concentration","tv","l2","changed","row_error",
            "column_error_per_row","sum_error","zero_fraction","minimum","direct_max","direct_scale")


def safe(x):
    return torch.where(x>0,x,torch.ones_like(x))


def rearrange(a,arm):
    """Leading dimensions are independent. Always use *live* conditional probabilities."""
    if arm=="a":
        return a
    mass = a.sum(-1,keepdim=True)
    if arm=="i":
        return mass*(a.sum(-2,keepdim=True)/safe(mass.sum(-2,keepdim=True)))
    require(arm=="s" and a.size(-2)%2==0,"pairing")
    order = torch.argsort(mass,dim=-2,stable=True)
    other = order.reshape(*order.shape[:-2],-1,2,1).flip(-2).reshape_as(order)
    partner = torch.empty_like(order).scatter_(-2,order,other)
    paired = mass.gather(-2,partner)
    amount = torch.minimum(mass,paired)
    share = amount/safe(mass)
    replace = amount/safe(paired)
    return (1-share)*a+replace*a.gather(-2,partner.expand_as(a))


def layer(stock,q,k,v,lo,hi,u,stop,arm,allowed,direct=False):
    rows = stop-u
    require(lo>=0 and lo<hi<=u<stop and rows%2==0,"row layout")
    query = q[:,:,u:stop].float()
    key = engine.repeat_kv(k[:,:,:stop],q.size(1)//k.size(1)).float()
    scores = (query@key.transpose(-1,-2))*(q.size(-1)**-.5)
    p = scores.masked_fill_(~allowed,-torch.inf).softmax(-1)
    source = p[...,lo:hi]
    altered = rearrange(source,arm)
    change = altered-source
    values = engine.repeat_kv(v[:,:,lo:hi],q.size(1)//v.size(1)).float()
    shift = change@values
    old = stock[:,u:stop].transpose(1,2)
    target = (old.float()+shift).to(stock.dtype)
    out = stock.clone()
    out[:,u:stop] = target.transpose(1,2)
    residual = scale = source.new_zeros(())
    if direct:
        all_v = engine.repeat_kv(v[:,:,:stop],q.size(1)//v.size(1)).float()
        y = p@all_v
        pp = p.clone()
        pp[...,lo:hi] = altered
        yy = pp@all_v
        residual = torch.maximum((yy-y-shift).abs().max(),(y-old.float()).abs().max())
        scale = y.abs().max()
    mass = source.sum(-1)
    # Simpson concentration per row, weighted by that row's reference mass.
    def concentration(a):
        return (a.square().sum(-1)/safe(mass)).sum()/safe(mass.sum())
    dose = torch.stack((mass.mean(),concentration(source),concentration(altered),
        change.abs().sum()/(2*safe(mass.sum())),shift.norm(dim=-1).mean(),
        (old!=target).flatten(-1).any(-1).float().mean(),change.sum(-1).abs().max(),
        change.sum(-2).abs().max()/rows,(p.sum(-1)-1).abs().max(),(mass==0).float().mean(),
        altered.amin(),residual,scale))
    untouched = (out[:,:u]==stock[:,:u]).all() & (out[:,stop:]==stock[:,stop:]).all()
    return out,dose,untouched


def validate(doses,arm,direct):
    d = torch.as_tensor(doses,dtype=torch.float64)
    require(d.shape==(28,len(MEASURES)) and d.isfinite().all() and (d>=0).all(),"invalid audit")
    require((d[:,0]>0).all() and (d[:,:4]<=1.00001).all() and d[:,6:9].amax()<5.e-6 and
            (d[:,5]<=1).all() and (d[:,9]<=1).all(),"mass or conservation")
    require((d[:,11]<=.025*d[:,12]+1.e-5).all() and (bool((d[:,12]>0).all()) if direct else
            bool((d[:,11:]==0).all())),"direct reconstruction")
    require(bool((d[:,3:6]==0).all()) if arm=="a" else bool((d[:,3:6]>0).all()),"ineffective intervention")


@contextmanager
def mixed(lm,pack,arm,direct):
    require(arm in ARMS and lm.n_layers==28 and not torch.backends.cuda.matmul.allow_tf32,"configuration")
    lo,hi = int(pack.ref_rows[0]),int(pack.ref_rows[-1])+1
    u,stop = int(pack.query_rows[0]),int(pack.query_rows[-1])+1
    require(hi-lo==576 and stop-u in range(192,545,32) and hi<=u and pack.ref_rows.tolist()==list(range(lo,hi))
            and pack.query_rows.tolist()==list(range(u,stop)),"contiguous rows")
    axis = torch.arange(stop,device=pack.embeds.device)
    allowed = axis[None,:]<=axis[u:,None]
    n = pack.embeds.size(1)
    table,name = engine.ALL_ATTENTION_FUNCTIONS,engine.ATTENTION_NAME
    original = table[name]
    require(original is engine._attention and engine._REQUEST is None,"instrumentation")
    evidence,checks = [],[]
    result = dict(columns=[lo,hi,u,stop],direct=direct)
    def attention(module,query,key,value,attention_mask=None,dropout=0.,scaling=None,is_causal=None,**kw):
        require(module.layer_idx==len(evidence) and query.shape==(1,28,n,128) and
                key.shape==value.shape==(1,4,n,128) and query.dtype==key.dtype==value.dtype==torch.bfloat16
                and module.is_causal and module.num_key_value_groups==7 and attention_mask is None and not dropout
                and is_causal is not False and scaling==128**-.5 and kw.get("sliding_window") is None,
                "prefill geometry")
        stock,extra = original(module,query,key,value,attention_mask,dropout,scaling,is_causal,**kw)
        out,dose,ok = layer(stock,query,key,value,lo,hi,u,stop,arm,allowed,direct)
        evidence.append(dose)
        checks.append(ok)
        return out,extra
    table[name] = attention
    try:
        yield result
    finally:
        table[name] = original
    require(len(evidence)==28 and torch.stack(checks).all().item() and engine._REQUEST is None,"scope")
    result["doses"] = torch.stack(evidence).tolist()
    validate(result["doses"],arm,direct)
