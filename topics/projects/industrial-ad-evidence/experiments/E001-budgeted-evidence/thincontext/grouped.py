"""DINO20d. Partitioned attention on the ordinary 64x64 grid, preserving every query.

No stride-one tokenizer. I variants evolve separate CLS states. S, H and
X variants have exactly one recurrent CLS query attending all keys.
"""
import math
import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from smalltower.stream import Program
from thincontext.layers import PLANS,Sparse

VARIANTS=("I0","I1","S0","SB","X0","H0")
GROUPS={k:PLANS[k] for k in ("D672","D784","D896","cycle","half")}
GROUPS.update({m:(896,m) for m in VARIANTS})


def bias(n,ref,enabled,device,dtype):
    if not enabled:
        return None
    buf=torch.zeros((1,1,1,n+8),dtype=dtype,device=device)
    buf[...,0]=math.log(n/ref)
    return buf[...,:n+1]


class Layout:
    def __init__(self,g,mode,device,dtype,ref=1369):
        assert mode in VARIANTS and g%2==0
        self.mode=mode
        self.independent=mode[0]=="I"
        self.m=2 if mode=="H0" else 4
        self.n=g*g//self.m
        p=torch.arange(g*g,device=device)
        r=(p//g)%2
        c=p%2
        order=torch.argsort(2*r+c if self.m==4 else r^c,stable=True)
        self.order=order
        self.restore=order.argsort()
        self.initial=torch.cat([p[:1],1+order])
        groups=1+p.reshape(self.m,self.n)
        groups=groups.flip(0) if mode=="X0" else groups
        self.pick=torch.cat([groups.new_zeros((self.m,1)),groups],1).flatten()
        self.pm=bias(self.n,ref,mode in ("I1","SB"),device,dtype)
        self.cm=bias(g*g,ref,mode=="SB",device,dtype)

    def start(self,x):
        y=x.index_select(1,self.initial)
        if self.independent:
            return y.index_select(1,self.pick).view(self.m,self.n+1,-1)
        return y

    def finish(self,y):
        z=y[:,1:].reshape(1,-1,y.shape[-1]).index_select(1,self.restore)
        # Only patch outputs enter the anomaly readout. No CLS ensemble is used.
        return torch.cat([y[:1,:1],z],1)

    def patch(self,layer,x):
        if self.mode=="I0":
            return layer(x)[0]
        a=layer.attention.attention
        y=layer.norm1(x)
        def attn(q,k,v,b):
            out=sdpa_attention_forward(a,a.transpose_for_scores(q),a.transpose_for_scores(k),
                a.transpose_for_scores(v),b,scaling=a.scaling,is_causal=False,dropout=0.)[0]
            return out.reshape(q.shape)
        k,v,q=a.key(y),a.value(y),a.query(y)
        if self.independent:
            z=attn(q,k,v,self.pm)
        else:
            def group(t):
                return t.index_select(1,self.pick).view(self.m,self.n+1,-1)
            patches=attn(q[:,1:].view(self.m,self.n,-1),group(k),group(v),self.pm)
            cls=attn(q[:,:1],k,v,self.cm)
            z=torch.cat([cls,patches.reshape(1,-1,x.shape[-1])],dim=1)
        x=layer.drop_path(layer.layer_scale1(layer.attention.output(z,y)))+x
        return layer.drop_path(layer.layer_scale2(layer.mlp(layer.norm2(x))))+x


class Grouped(Program):
    def __init__(self,tower,side,mode):
        cfg=tower.network.config
        assert side==896 and cfg.image_size==518 and cfg.patch_size==14
        self.layout=Layout(64,mode,tower.device,tower.precision)
        self.variant=mode
        super().__init__(tower,side)

    def encode(self,a):
        x=self.layout.start(self.tower.network.embeddings(self.tower.normalize(a)))
        for layer in self.tower.network.encoder.layer:
            x=self.layout.patch(layer,x)
        return self.tower.tap(self.layout.finish(x),self.side)


def make(tower,side,mode):
    cls=Grouped if mode in VARIANTS else Sparse
    return cls(tower,side,mode)
