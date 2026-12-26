"""Exact, label-free greedy selection. All user-visible rectangles are (x,y,s)."""
from __future__ import annotations
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
from math import isqrt
import numpy as np
import torch
from .provenance import ROOT

# Internally the hotspot fraction has integer units of 1/1000, area of 1/100.
PRIMARY = ((10, 10),)
AREAS = ((10, 10), (5, 10), (20, 10))
SENSITIVITY = ((10, 1), (10, 5), (10, 20))
ALL = AREAS + SENSITIVITY


def side(w, h, area):
    s = min(isqrt(area*w*h//200), min(w,h), max(w,h)//2)
    if s < 1:
        raise ValueError('raster too small for two square windows')
    return s


@lru_cache(maxsize=128)
def grid(w,h,area):
    s = side(w,h,area)
    def starts(length):
        a = list(range(0,length-s+1,max(1,s//8)))
        if a[-1] < length-s:
            a.append(length-s)
        return a
    xs,ys = starts(w),starts(h)
    x,y = np.tile(xs,len(ys)),np.repeat(ys,len(xs))
    valid = (x>=s)|(x+2*s<=w)|(y>=s)|(y+2*s<=h)
    assert valid.any()
    return x,y,s,valid


def uniform(w,h,area):
    s = side(w,h,area)
    center = lambda n,q: (n*q-2*s+2)//4
    if w>=h:
        return (center(w,1),center(h,2),center(w,3),center(h,2),s)
    return (center(w,2),center(h,1),center(w,2),center(h,3),s)


@lru_cache(maxsize=48)
def random_pairs(w,h,area):
    # Rejection sampling is exactly uniform over legal ordered pairs.
    x,y,s,_ = grid(w,h,area)
    pairs = []
    for seed in range(42,62):
        gen = np.random.Generator(np.random.PCG64(seed))
        while True:
            a,b = gen.integers(len(x),size=2)
            if abs(x[a]-x[b])>=s or abs(y[a]-y[b])>=s:
                pairs.append(tuple(map(int,(x[a],y[a],x[b],y[b],s))))
                break
    return tuple(pairs)


def tie(uid,x,y,s):
    return sha256(f'42/{uid}/{x}/{y}/{s}/{s}'.encode('utf8')).digest()


def greedy(uid,w,h,area,values,denom=1):
    x,y,s,valid=grid(w,h,area)
    assert values.shape == x.shape and denom > 0
    def best(allowed):
        v=values.max(where=allowed,initial=-1)
        ix=np.flatnonzero(allowed & (values==v))
        if not len(ix):
            raise ValueError('no compatible square')
        i=ix[0] if len(ix)==1 else min(ix,key=lambda a:tie(uid,x[a],y[a],s))
        return i,int(v)/denom,len(ix)
    i,one,n1=best(valid)
    j,two,n2=best((np.abs(x-x[i])>=s)|(np.abs(y-y[i])>=s))
    return [int(x[i]),int(y[i]),int(x[j]),int(y[j]),int(s),one,two,n1,n2]


def rectangle_counts(mask,w,h,area):
    x,y,s,_ = grid(w,h,area)
    z=np.pad(mask,((1,0),(1,0))).cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
    return z[y+s,x+s]-z[y,x+s]-z[y+s,x]+z[y,x]


def from_counts(uid,w,h,area,hot,gt,eq,counts):
    # An integral score in an exact common denominator. Quota can be fractional.
    quota=hot*w*h-1000*gt
    assert eq>0 and 0 < quota <= 1000*eq
    s=side(w,h,area)
    denom=1000*eq*s*s
    assert denom < 2**63
    values=counts[:,0].astype(np.int64)*(1000*eq) + counts[:,1].astype(np.int64)*quota
    assert values.min() >= 0 and values.max() <= denom
    return greedy(uid,w,h,area,values,denom)


def cpu_select(native,uid,variants=PRIMARY):
    """Independent NumPy reference and selector for restored E001 maps."""
    h,w=native.shape
    if not (np.isfinite(native).all() and native.min()>=0):
        raise ValueError('invalid heat map')
    result=[]
    for area,hot in variants:
        k=(h*w*hot+999)//1000
        v=np.partition(native.ravel(),-k)[-k]
        a,b=native>v,native==v
        counts=np.stack([rectangle_counts(t,w,h,area) for t in (a,b)],axis=1)
        result.append([area,hot,*from_counts(uid,w,h,area,hot,int(a.sum()),int(b.sum()),counts)])
    return result


@lru_cache(maxsize=1)
def library():
    lib=ct.CDLL(str(ROOT/'build/integrals.so'))
    p,i=ct.c_void_p,ct.c_int
    for name,args in [('radix',[p,p,p,p,i,p]),('positives',[p,p,p,p,p,i,p]),
                      ('measure',[p,p,p,i,i,p,i,p,i,p,p]),('ap_terms',[p,i,p,i,p,p]),
                      ('restore',[p,p,i,i,i,i,i,p])]:
        fun=getattr(lib,name)
        fun.argtypes=args
        fun.restype=i
    return lib


def ok(rc):
    if rc:
        raise RuntimeError(f'CUDA call returned error {rc}')


def stream():
    return torch.cuda.current_stream().cuda_stream


def cub(fun,*args):
    size=ct.c_size_t()
    ok(fun(None,ct.byref(size),*args,stream()))
    temp=torch.empty(size.value,dtype=torch.uint8,device='cuda')
    ok(fun(temp.data_ptr(),ct.byref(size),*args,stream()))


def sort_u32(values):
    assert values.is_contiguous() and values.is_cuda and values.element_size()==4 and values.numel()<2**31
    out=torch.empty_like(values)
    cub(library().radix,values.data_ptr(),out.data_ptr(),values.numel())
    return out


def to_native(source,h,w,out=None):
    a,b=source.shape[-2:]
    assert source.dtype==torch.float32 and source.is_cuda and source.is_contiguous()
    if (a,b)==(h,w):
        return source if out is None else out.copy_(source)
    if out is None:
        out=source.new_empty((*source.shape[:-2],h,w))
    n=source.numel()//(a*b)
    assert out.is_contiguous() and out.numel()==n*h*w and n*h*w<2**31
    ok(library().restore(source.data_ptr(),out.data_ptr(),n,a,b,h,w,stream()))
    return out


def image_score(effective):
    k=(effective.numel()+999)//1000
    return torch.topk(effective.reshape(-1),k,largest=True,sorted=True).values.mean()


@lru_cache(maxsize=64)
def _cuda_grid(w,h,variants):
    assert w < 65536 and w*h < 2**31
    hot=list(dict.fromkeys(k for area,k in variants))
    parts=[]
    for area,k in variants:
        x,y,s,_=grid(w,h,area)
        parts.append(np.stack([x,y,np.full_like(x,s),np.full_like(x,hot.index(k))],axis=1))
    coords=torch.as_tensor(np.concatenate(parts).astype(np.int32),device='cuda')
    kth=torch.tensor([(w*h*k-1)//1000 for k in hot],dtype=torch.int32,device='cuda')
    return hot,kth,coords


def gpu_select(effective,uid,w,h,variants=PRIMARY,save=False):
    """Return native locations and pre-resize image score, optionally lossless score evidence."""
    assert effective.ndim==2 and effective.dtype==torch.float32
    raw=effective.contiguous()+0.0  # -0 -> +0
    score=image_score(raw)
    native=to_native(raw,h,w)
    sorted_=sort_u32(native)
    hot,kth,coords=_cuda_grid(w,h,variants)
    rows=torch.empty(len(hot)*h*(w+1),dtype=torch.int32,device='cuda')
    output=torch.empty(4*len(hot)+2*len(coords),dtype=torch.int32,device='cuda')
    ok(library().measure(native.data_ptr(),sorted_.data_ptr(),rows.data_ptr(),w,h,kth.data_ptr(),
                         len(hot),coords.data_ptr(),len(coords),output.data_ptr(),stream()))
    packed=output.cpu().numpy()
    meta=packed[:4*len(hot)].reshape(-1,4)
    if meta[:,3].any():
        raise ValueError('nonfinite or negative heat map')
    result=[]
    at=4*len(hot)
    for area,k in variants:
        gt,eq=map(int,meta[hot.index(k),:2])
        end=at+2*len(grid(w,h,area)[0])
        counts=packed[at:end].reshape(-1,2)
        result.append([area,k,*from_counts(uid,w,h,area,k,gt,eq,counts)])
        at=end
    assert at==packed.size
    return dict(windows=result,score=float(score),empty=bool(meta[0,2])), (packed if save else None)


def gpu_ap(packed, positive_count):
    """Packed (float32_bits<<1 | GT). Sort one full category before grouping exact ties."""
    n=packed.numel()
    if not 0<positive_count<n:
        return None
    keys=sort_u32(packed)
    # One element per positive in descending score, paired labels kept in keys.
    positive=keys.new_empty(positive_count)
    count=keys.new_empty(1)
    cub(library().positives,keys.data_ptr(),positive.data_ptr(),count.data_ptr(),n)
    if int(count)!=positive_count:
        raise ValueError('positive pixel count changed')
    terms=keys.new_empty(positive_count,dtype=torch.float64)
    ok(library().ap_terms(keys.data_ptr(),n,positive.data_ptr(),positive_count,terms.data_ptr(),stream()))
    return float(terms.sum()/positive_count)
