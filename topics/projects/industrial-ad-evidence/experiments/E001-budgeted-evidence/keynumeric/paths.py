"""Equivalent attention layouts for the 196 cells immediately after rank 98."""
import math
import numpy as np
import torch
import torch.nn.functional as F
from reexpand.cross_times import L,H,keys
from reexpand.context_width import asymmetric

S=1+4*L
N=H-L
LEFT=785+3*L
RIGHT=785+3*H
LOG4=math.log(4)
ROUND=float(np.float16(LOG4))
REST=float(np.float16(ROUND-LOG4))


def indices(device):
    # R expands each coarse key to four contiguous copies.
    base=torch.arange(LEFT,device=device)
    reps=torch.cat([base[:S],base[S:S+N].repeat_interleave(4),base[S+N:]])
    stretch=torch.arange(RIGHT,device=device)
    order=torch.cat([stretch[:S],stretch[S:S+4*N].view(N,4).T.flatten(),stretch[S+4*N:]])
    assert len(reps)==len(order)==RIGHT
    return reps,order


def bias(method,device,dtype):
    if method=="raw":
        return None
    n=LEFT if method in ("next","exact","clean") else RIGHT
    a=torch.full((((n+7)//8)*8,),REST if method in ("exact","pad") else 0.,device=device,dtype=dtype)
    if method in ("next","exact","clean","pad"):
        a[S:S+N]=LOG4 if method=="clean" else ROUND
    if method=="pad":
        a[LEFT:]=-torch.inf
    return a[None,None,None,:n]


def qkv(layer,x,source):
    a=layer.attention.attention
    h=layer.norm1(x)
    c=h if x is source else layer.norm1(source)
    return tuple(a.transpose_for_scores(u).contiguous() for u in (a.query(h),a.key(c),a.value(c)))


def layouts(q,k,v,rule,idx,order):
    def alter(x):
        if rule in ("raw","quad","order"):
            x=x.index_select(2,idx)
            if rule=="order":
                x=x.index_select(2,order)
        if rule=="pad":
            x=torch.cat((x,x[:,:,:RIGHT-LEFT]),2)
        return x
    return q,alter(k),alter(v),bias(rule,q.device,q.dtype)


def attend(q,k,v,b):
    return F.scaled_dot_product_attention(q,k,v,attn_mask=b,dropout_p=0.,is_causal=False,scale=.125)


def ref(q,k,v,b):
    score=(q.double()@k.double().transpose(-2,-1))*.125
    if b is not None:
        score+=b.double()
    return score.softmax(dim=-1)@v.double()
