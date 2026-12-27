"""NP01. Matched diagonal anchors isolate pair direction from position selection."""
import torch

PROMPTS={
    'high':'Is the liquid level in this juice bottle too high? Answer Yes or No only.',
    'low':'Is the liquid level in this juice bottle too low? Answer Yes or No only.',
    'empty':'Is this juice bottle empty? Answer Yes or No only.',
    'free':'How high is the liquid level in this juice bottle? Answer with one adjective only.'}
WORDS=('Yes','No','High','Low','Empty')
ARMS=('full','mean','mean2','horizontal','vertical','left','top')

def groups(device):
    ids=torch.arange(196,device=device)
    tiles=ids.reshape(7,2,7,2).transpose(1,2).reshape(49,4)
    h=tiles.reshape(98,2)
    v=tiles[:,[0,2,1,3]].reshape(98,2)
    mixed=torch.where(((tiles[:,0]//28+tiles[:,0]%14//2)%2==1)[:,None,None],
                      v.reshape(49,2,2),h.reshape(49,2,2)).reshape(98,2)
    diagonal=tiles[:,[0,3]].flatten()
    for arm,rows,anchors in (
            ('full',ids[:,None],ids),('mean',tiles,tiles[:,0]),('mean2',mixed,mixed[:,0]),
            ('horizontal',h,diagonal),('vertical',v,diagonal),('left',h,h[:,0]),('top',v,v[:,0])):
        ix,order=anchors.sort()
        chosen=rows[order]
        assert (ix[1:]>ix[:-1]).all() and (chosen==ix[:,None]).any(1).all()
        assert torch.equal(chosen.flatten().sort().values,ids)
        yield arm,chosen,ix

def formats(v):
    for arm,rows,ix in groups(v.device):
        yield arm,v[rows].float().mean(1).to(v.dtype),ix
