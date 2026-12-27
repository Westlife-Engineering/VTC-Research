"""NV02. Fixed 15 slots. No access to chart labels or mask locations."""
import torch

PROMPT='How many yellow pushpins are in this compartment? Answer with one digit only.'
ARMS=('scene4_global','scene4','scene1','tile4','tile1','tile16','tile16to4')
def slots(n=14):
    # A token with center exactly on a boundary is assigned to the next interval.
    for y in range(3):
        ys=[j for j in range(n) if (2*j+1)*3//(2*n)==y]
        for x in range(5):
            xs=[i for i in range(n) if (2*i+1)*5//(2*n)==x]
            yield ys,xs

def split(xs):
    return xs[:len(xs)//2],xs[len(xs)//2:]

def partitions():
    for ys,xs in slots():
        yield [[14*y+x for y in gy for x in gx] for gy in split(ys) for gx in split(xs)]

def pool(v):
    assert len(v)==196
    fp=v.float()
    blocks=list(partitions())
    nested=[[fp[t].mean(0) for t in b] for b in blocks]
    one=[fp[[j for t in b for j in t]].mean(0) for b in blocks]
    four=torch.stack([torch.stack(a) for a in nested]).to(v.dtype)
    anchor=torch.tensor([[t[0] for t in b] for b in blocks],device=v.device)
    return four,torch.stack(one)[:,None].to(v.dtype),anchor

def crops(im):
    w,h=im.size
    for y in range(3):
        for x in range(5):
            yield im.crop(((w*x+4)//5,(h*y+2)//3,(w*(x+1)+4)//5,(h*(y+1)+2)//3))

def shrink(v):
    assert v.ndim==3 and v.shape[1]==16
    return v.float().reshape(len(v),2,2,2,2,-1).mean((2,4)).reshape(len(v),4,-1).to(v.dtype)
