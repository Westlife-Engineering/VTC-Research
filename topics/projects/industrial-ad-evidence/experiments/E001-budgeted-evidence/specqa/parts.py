"""NT02. Switch native and repeated projected rows at constant slot count."""
from itertools import product
import numpy as np
import torch

CORE="RCBF"
LAYOUTS=tuple(a+b for a,b in product(CORE,repeat=2))+("AR","RA","AA","EF","FE","EE","LR","RL","UR","RU")


def coverage(xy):
    masks=[]
    blocks=[]
    for x,y in xy:
        assert x%2 and y%2 and 1<=x<14 and y in (5,7,9)
        mask=np.zeros((392,392),bool)
        mask[y*28-16:y*28+16,x*28-28:x*28+28]=True
        touched=mask.reshape(7,56,7,56).sum(axis=(1,3)).reshape(-1)
        tile,=np.flatnonzero(touched)
        assert touched[tile]==1792==mask.sum()
        masks.append(mask)
        blocks.append(int(tile))
    assert len(blocks)==2 and not (masks[0]&masks[1]).any()
    shift=14 if xy[0][1]<9 else -14
    shifted=[j+shift for j in blocks]
    allcells=set(range(49))
    assert len(set(blocks+shifted))==4 and set(shifted)<=allcells
    return dict(R=[],C=blocks,B=sorted(allcells-set(blocks)),F=list(range(49)),
         A=shifted,E=sorted(allcells-set(shifted)),L=blocks[:1],U=blocks[1:])


def hybrid(view,groups):
    full,ix=view["variants"]["F"]
    copy,j=view["variants"]["R"]
    assert torch.equal(ix,j) and len(ix)==196
    block=(ix//28)*7+(ix%14)//2
    energy=(full.float()-copy.float()).square().sum(1)
    energy=energy[block.argsort(stable=True)].view(49,4).sum(1).double().tolist()
    masks={a:torch.isin(block,ix.new_tensor(ids)) for a,ids in groups.items()}
    assert torch.equal(masks["C"],~masks["B"]) and torch.equal(masks["E"],~masks["A"])
    choices={}
    for a,m in masks.items():
        x=torch.where(m[:,None],full,copy)
        assert int(m.sum())==4*len(groups[a])
        choices[a]=(x,ix)
    return choices,energy
