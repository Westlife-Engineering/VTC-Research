"""Dense cells and sparse holes receive the same treatment. Endpoints are actual right cuts."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import ctypes as ct
import os
import shutil
import subprocess

import numpy as np
from common6 import R, require, hashfile, digest

HERE = Path(__file__).resolve().parent
ROOT = R/'extension/threshold_surface'
FLAGS = ['-std=c++17','-shared','-fPIC','-O3','-fno-fast-math','-ffp-contract=off','-Wall','-Wextra']
RULES = ('cells','area','scaled_width')


@lru_cache(maxsize=1)
def kernel():
    src = HERE/'su_boxes.cpp'
    binary = shutil.which('g++')
    version = subprocess.check_output([binary,'--version'], text=True).splitlines()[0]
    meta = dict(source=hashfile(src), compiler=binary, version=version, flags=FLAGS)
    dst = ROOT/('rectangles-'+digest(meta)+'.so')
    if not dst.is_file():
        with TemporaryDirectory(dir=ROOT) as work:
            obj = Path(work)/'rectangles.so'
            subprocess.run([binary,*FLAGS,str(src),'-o',str(obj)],check=True)
            obj.chmod(0o500)
            try:
                os.link(obj,dst)
            except FileExistsError:
                require(hashfile(dst)==hashfile(obj),'rectangle binary')
    fn = ct.CDLL(str(dst)).surface_rectangles
    def ptr(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype,flags=('ALIGNED','C_CONTIGUOUS'))
    fn.argtypes = [ct.c_int,ct.c_int,ptr(np.float64),ptr(np.float64),ct.c_int,
                   ptr(np.int32),ptr(np.int32),ptr(np.int32),ptr(np.float64)]
    fn.restype = ct.c_int
    return fn,dict(**meta,library=hashfile(dst))


def boxes(u,t,i,j):
    axes = [np.ascontiguousarray(v,np.float64) for v in (u,t)]
    require(all(v.ndim==1 and np.all(np.diff(v)>0) for v in axes) and i.shape==j.shape
            and i.ndim==1 and all(v.dtype.kind in 'iu' and (not len(v) or (v.min()>=0 and v.max()<len(ax)))
                                   for v,ax in zip((i,j),axes,strict=True)), 'box coordinates')
    values = np.empty(3,np.float64)
    border = np.empty((3,4),np.int32)
    fn,_ = kernel()
    errno=fn(len(u),len(t),*axes,len(i),np.ascontiguousarray(i,np.int32),
             np.ascontiguousarray(j,np.int32),border,values)
    require(errno==0,'expected strictly ordered rows and columns')
    return {k:tuple(int(y)for y in b) for k,b,v in zip(RULES,border,values,strict=True) if v>=0}


def split(u,t,b):
    i,j,a,c = b
    x = u[i-1] if i else -np.inf
    y = t[a-1] if a else -np.inf
    return x,u[j],y,t[c]


def high_codes(axes, risks, splits, cp, loc, actions=None):
    """Collapse identical actions exactly. A high set and its concentrated count suffice.

    Within any given high set all CP cut sets are nested, with ties unsplit. Equality of
    their cardinalities therefore means equality of the actual subset. Encode only
    active endpoints of disjoint L/U/B families, including degenerate thresholds.
    """
    def signal(k):
        return np.concatenate([axes[f'{k}-{p}-{d}'] for p,d in splits])
    c=signal(cp)
    nc=len(axes[cp])
    out=np.empty((len(loc),3),np.uint32)
    registry={}
    n=len(c)
    hcount=np.empty(len(loc),np.uint16)
    for k,key in enumerate(risks):
        z=signal(key)
        cuts=axes[key]
        a,b=np.searchsorted(loc[:,0],[k*nc,(k+1)*nc])
        if a==b:
            continue
        u,line,t=loc[a:b,:3].T
        u=u-k*nc
        order=np.argsort(z,kind='stable')
        ranks=np.searchsorted(z[order],cuts)
        ci=np.searchsorted(axes[cp],c[order])
        require(np.all(axes[cp][ci]==c[order]) and n<65536,'CP rank')
        lookup=np.zeros(len(cuts),np.uint32)
        for state in np.unique(t):
            bits=np.packbits(z>=cuts[state]).tobytes()
            lookup[state]=registry.setdefault(bits,len(registry))
        out[a:b,0]=line
        out[a:b,1]=lookup[t]
        hcount[a:b]=n-ranks[t]
        breaks=np.r_[0,1+np.flatnonzero(u[1:]!=u[:-1]),len(u)]
        prefix=np.empty(n+1,np.int32)
        prefix[-1]=0
        for start,stop in zip(breaks[:-1],breaks[1:],strict=True):
            np.cumsum((ci>=u[start])[::-1],dtype=np.int32,out=prefix[-2::-1])
            out[a+start:a+stop,2]=prefix[ranks[t[start:stop]]]
    require(hcount.max()<=n and np.all(out[:,2]<=hcount),'action counts')
    if actions is not None:
        base=int(np.max(actions))+2
        require(np.min(actions)>=0 and base**3 < 2**32,'coding alphabet')
        active=np.zeros(len(loc),np.uint32)
        for j,use in enumerate((hcount<n,out[:,2]>0,out[:,2]<hcount)):
            active*=base
            active+=np.where(use,actions[out[:,0],j]+1,0).astype(np.uint32)
        out[:,0]=active
    return out,hcount
