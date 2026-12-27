"""Separable integer kernels. Each sees the uint8 output of the preceding step."""
from functools import lru_cache
import numpy as np
import torch
import triton
import triton.language as tl
from fastpixels.coeff import SRC,SIDES,SHIFT,coefficients,ACCEPTED


@triton.jit
def _pass(X,Y,Starts,W,cols,Horizontal:tl.constexpr,Taps:tl.constexpr,
          Shift:tl.constexpr,Block:tl.constexpr):
    row=tl.program_id(0)
    x=tl.program_id(1)*Block+tl.arange(0,Block)
    mask=x<cols
    if Horizontal:
        j=x//3
        src=tl.load(Starts+j,mask,other=0)
    else:
        j=row
        src=tl.load(Starts+j)
    accum=tl.full((Block,),1 << (Shift-1),tl.int32)
    for k in tl.static_range(Taps):
        pos=tl.minimum(src+k,1023)
        if Horizontal:
            weight=tl.load(W+j*Taps+k,mask,other=0)
            ix=row*3072+pos*3+x%3
        else:
            weight=tl.load(W+j*Taps+k)
            ix=pos*cols+x
        sample=tl.load(X+ix,mask,other=0).to(tl.int32)
        accum+=weight*sample
    v=tl.maximum(0,tl.minimum(255,accum>>Shift))
    tl.store(Y+row*cols+x,v,mask=mask)


@lru_cache(maxsize=32)
def _load(side,index):
    lo,w=coefficients(side)
    device=torch.device("cuda",index)
    return torch.from_numpy(lo).to(device),torch.from_numpy(w).to(device)


def device_rgb(image,device="cuda"):
    """Upload the current PIL RGB without keeping any image in the cache."""
    target=torch.device(device)
    if target.type!="cuda" or image.mode!="RGB" or image.size!=(SRC,SRC):
        raise ValueError("expected CUDA and one 1024x1024 PIL RGB")
    return torch.from_numpy(np.array(image,copy=True)).to(target)


def resize(rgb,side):
    """Return a fresh contiguous HWC uint8 on the input's current CUDA stream."""
    if not (rgb.is_cuda and rgb.dtype==torch.uint8 and rgb.is_contiguous() and tuple(rgb.shape)==(SRC,SRC,3)):
        raise ValueError("expected contiguous CUDA uint8 [1024,1024,3]")
    if not isinstance(side,int) or side not in ACCEPTED:
        raise ValueError("unsupported output size")
    with torch.cuda.device(rgb.device):
        starts,w=_load(side,rgb.device.index)
        temp=rgb.new_empty((SRC,side,3))
        result=rgb.new_empty((side,side,3))
        width=side*3
        block=256
        tiles=triton.cdiv(width,block)
        _pass[(SRC,tiles)](rgb,temp,starts,w,width,True,w.shape[1],SHIFT,block,num_warps=4)
        _pass[(side,tiles)](temp,result,starts,w,width,False,w.shape[1],SHIFT,block,num_warps=4)
    return result


def prepare(sides=SIDES,device="cuda"):
    """Install coefficients and compile kernels for one or more approved sizes."""
    if isinstance(sides,int):
        sides=(sides,)
    x=torch.zeros((SRC,SRC,3),device=device,dtype=torch.uint8)
    for side in sides:
        resize(x,side)
    torch.cuda.synchronize(x.device)
