"""DINO20. Full queries, sparse spatial coverage of key/value inputs only."""
import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from smalltower.stream import Program

VARIANTS=("fixed","shift","cycle","mean","ends","front","back","half")
PLANS={"D672":(672,"native"),"D784":(784,"native"),"D896":(896,"native"),
       **{k:(896,k) for k in VARIANTS}}


def schedule(name):
    if name=="native":
        return ("native",)*12
    if name=="identity":
        return ("all",)*12
    if name=="mean":
        return ("mean",)*12
    if name=="half":
        return ("even","odd")*6
    if name=="fixed":
        return (0,)*12
    if name=="shift":
        return (3,)*12
    assert name in ("cycle","ends","front","back")
    first,last={"cycle":(0,0),"ends":(2,2),"front":(3,0),"back":(0,3)}[name]
    return tuple("native" if j<first or j>=12-last else j%4 for j in range(12))


def selector(g,mode,device):
    if mode in ("native","mean","all"):
        return mode
    ix=torch.arange(g*g,device=device)
    phase=(ix//g%2)*2+ix%2
    take=(phase==mode if isinstance(mode,int) else ((phase==0)|(phase==3))==(mode=="even"))
    return torch.cat([ix[:1],1+ix[take]])


def context(y,rule):
    if isinstance(rule,torch.Tensor):
        return y.index_select(1,rule)
    if rule=="all":
        return y
    assert rule=="mean"
    g=int((y.shape[1]-1)**.5)
    tokens=y[:,1:].reshape(1,g//2,2,g//2,2,-1)
    return torch.cat([y[:,:1],tokens.mean((2,4)).reshape(1,-1,y.shape[-1])],1)


def block(layer,x,rule):
    if isinstance(rule,str) and rule=="native":
        return layer(x)[0]
    h=layer.norm1(x)
    c=context(h,rule)
    sa=layer.attention.attention
    k=sa.transpose_for_scores(sa.key(c))
    v=sa.transpose_for_scores(sa.value(c))
    q=sa.transpose_for_scores(sa.query(h))
    out=sdpa_attention_forward(sa,q,k,v,None,dropout=0.,is_causal=False,scaling=sa.scaling)[0]
    out=layer.attention.output(out.reshape(x.shape),h)
    x=layer.drop_path(layer.layer_scale1(out))+x
    out=layer.layer_scale2(layer.mlp(layer.norm2(x)))
    return layer.drop_path(out)+x


class Sparse(Program):
    def __init__(self,tower,side,variant):
        assert side%28==0
        self.variant=variant
        modes=schedule(variant)
        rules={k:selector(side//14,k,tower.device) for k in set(modes)}
        self.layers=[(b,rules[m]) for b,m in zip(tower.network.encoder.layer,modes,strict=True)]
        super().__init__(tower,side)

    def encode(self,a):
        px=self.tower.normalize(a)
        x=self.tower.network.embeddings(px)
        for layer,rule in self.layers:
            x=block(layer,x,rule)
        return self.tower.tap(x,self.side)
