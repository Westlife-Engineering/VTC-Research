"""Per-axis adaptive antialiasing. A regular lattice must match PIL bicubic RGB."""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
from common import OUT, sha

SIDE = 392
ORIG = 1024
LIMIT = 24
KERNEL = r"""
#include <cstdint>
#include <algorithm>
static inline uint8_t finish(int s) {
    return (uint8_t)std::min(255,std::max(0, s>>22));
}
extern "C" void resize(const uint8_t* __restrict im, uint8_t* __restrict tmp, uint8_t* __restrict out,
                       const int* __restrict y, const int* __restrict x) {
    constexpr int src=1024, dst=392, cols=dst*3;
    constexpr int start=1<<21;
    for(int row=0;row<src;++row) {
        for(int c=0;c<dst;++c) {
            const int *v=x+26*c;
            int r=start,g=start,b=start;
            const uint8_t* t = im+(row*src+v[0])*3;
            for(int j=0;j<v[1];j++) {
                int k=v[j+2];
                r+=t[3*j]*k; g+=t[3*j+1]*k; b+=t[3*j+2]*k;
            }
            uint8_t* pix=tmp+3*(row*dst+c);
            pix[0]=finish(r); pix[1]=finish(g); pix[2]=finish(b);
        }
    }
    int accum[cols];
    for(int row=0;row<dst;++row) {
        const int* w=y+26*row;
        std::fill_n(accum,cols,start);
        for(int j=0;j<w[1];++j) {
            const uint8_t* a=tmp+(w[0]+j)*cols;
            int k=w[2+j];
            for(int i=0;i<cols;++i) accum[i]+=a[i]*k;
        }
        for(int i=0;i<cols;++i) out[row*cols+i]=finish(accum[i]);
    }
}
"""


@lru_cache(None)
def init():
    folder=Path(OUT)
    source=folder/"adaptive.cpp"
    so=folder/"adaptive.so"
    source.write_text(KERNEL)
    command=["g++","-std=c++17","-O3","-march=native","-fPIC","-shared",str(source),"-o",str(so)]
    subprocess.run(command,check=True,timeout=60)
    print("compiled",command,sha(so.read_bytes()),subprocess.check_output(["g++","--version"],text=True).splitlines()[0])
    f=ctypes.CDLL(str(so)).resize
    f.argtypes=[ctypes.c_void_p]*5
    f.restype=None
    return f


def inverse(density,output):
    knots=np.r_[0.,np.cumsum(density)/len(density)]
    assert abs(knots[-1]-1)<1e-12 and np.min(density)>.599999 and np.max(density)<1.400001
    knots[-1]=1.
    return np.interp(output,knots,np.linspace(0,1,len(knots)))


def cells(grid):
    bounds=np.stack([inverse(d,np.arange(15)/14) for d in grid])
    h,w=np.diff(bounds,axis=-1)
    area=np.outer(h,w).ravel()
    assert np.all(area>0) and abs(area.sum()-1)<1.e-12
    return bounds,area


def kernel(density):
    scale=ORIG/SIDE
    edge=ORIG*inverse(density,np.arange(SIDE+1)/SIDE)
    centers=ORIG*inverse(density,(np.arange(SIDE)+.5)/SIDE)
    widths=np.diff(edge)
    if np.all(density==1):
        assert np.max(abs(centers-(np.arange(SIDE)+.5)*scale)) < 1e-10
        centers=(np.arange(SIDE)+.5)*scale
        widths[:]=scale
    assert np.min(widths)>=1
    lo=np.maximum(0,(centers-2*widths+.5).astype(int))
    hi=np.minimum(ORIG,(centers+2*widths+.5).astype(int))
    assert np.all((hi>lo)&(hi-lo<=LIMIT))
    index=lo[:,None]+np.arange(LIMIT)
    t=abs((index-centers[:,None]+.5)*(1/widths[:,None]))
    f=np.where(t<1,((1.5*t-2.5)*t*t+1),np.where(t<2,(((t-5)*t+8)*t-4)*-.5,0))
    f[index>=hi[:,None]]=0
    weight=f/f.sum(1,keepdims=True)
    assert abs(weight).sum(1).max()<1.5
    fixed=np.trunc(weight*2**22+np.sign(f)*.5)
    assert np.all(abs(fixed).sum(1)*255+2**21 < 2**31)
    return np.column_stack([lo,hi-lo,fixed]).astype(np.int32,order="C")


class Resample:
    def __init__(self,grid):
        self.y,self.x=[kernel(c) for c in grid]
        self.tmp=np.empty((ORIG,SIDE,3),np.uint8)
        self.fn=init()

    def __call__(self,image):
        assert image.size==(ORIG,ORIG) and image.mode=="RGB"
        x=np.asarray(image)
        assert x.flags.c_contiguous and x.dtype==np.uint8 and x.shape==(ORIG,ORIG,3)
        out=np.empty((SIDE,SIDE,3),np.uint8)
        self.fn(x.ctypes.data,self.tmp.ctypes.data,out.ctypes.data,self.y.ctypes.data,self.x.ctypes.data)
        return Image.fromarray(out)
