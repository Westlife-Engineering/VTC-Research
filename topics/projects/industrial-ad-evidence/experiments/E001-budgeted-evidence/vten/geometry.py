"""Exact nearest-area supports for two patch centers in a rectangular sensor."""
from functools import lru_cache
from math import gcd,ceil,sqrt
import numpy as np

BUDGETS = (512,2048,8192)
GEOMS = ("native","square")


def budgets(height,width):
    return tuple((height*width*k+2**19)//2**20 for k in BUDGETS)


class Frame:
    def __init__(self,h,w,how,counts=None):
        assert how in GEOMS
        self.h,self.w = h,w
        self.sy,self.sx = (1,1) if how=="native" else (w//gcd(h,w),h//gcd(h,w))
        self.counts = counts if counts else budgets(h,w)
        self.one = lru_cache(maxsize=128)(self._one)
        self.cut = lru_cache(maxsize=4096)(self._cut)

    def distance(self,n,j,y,x):
        cy,cx = divmod(int(j),n)
        a = ((2*y+1)*n-(2*cy+1)*self.h)*self.sy
        b = ((2*x+1)*n-(2*cx+1)*self.w)*self.sx
        return a*a+b*b

    def _one(self,n,j):
        # A rectangle of u by v pixels fits on the inward side of the
        # containing pixel in each axis. Its far corner bounds the search.
        m = max(self.counts)
        u = ceil(sqrt(m*self.sx/self.sy))
        v = ceil(m/u)
        assert u*2<=self.h and v*2<=self.w and u*v>=m
        r = ceil(np.hypot((u+1)*self.sy,(v+1)*self.sx))
        cy,cx = divmod(j,n)
        y0 = (2*cy+1)*self.h//(2*n)
        x0 = (2*cx+1)*self.w//(2*n)
        yr,xr = r//self.sy+2,r//self.sx+2
        y = np.arange(max(0,y0-yr),min(self.h,y0+yr+1),dtype=np.int64)[:,None]
        x = np.arange(max(0,x0-xr),min(self.w,x0+xr+1),dtype=np.int64)[None,:]
        d = self.distance(n,j,y,x)
        boundary = np.partition(d.ravel(),m-1)[m-1]
        a,b = np.nonzero(d<=boundary)
        return y[a,0],x[0,b],d[a,b]

    def _cut(self,n,i,j):
        # Distances and raster ids form an ordered pair, not a packed int:
        # the squared distances on a normalized rectangle can be large.
        assert 0<=i<j<n*n
        pieces = []
        for k,t in ((i,j),(j,i)):
            y,x,d = self.one(n,k)
            other = self.distance(n,t,y,x)
            keep = d<=other if k==i else d<other
            pieces.append((d[keep],y[keep]*self.w+x[keep]))
        values = np.concatenate([z[0] for z in pieces])
        ids = np.concatenate([z[1] for z in pieces])
        ranks = np.array(self.counts)-1
        thresholds = np.partition(values,ranks)[ranks]
        ends = []
        for threshold,b in zip(thresholds,self.counts,strict=True):
            skip = int((values<threshold).sum())
            ties = ids[values==threshold]
            pos = b-skip-1
            end = np.partition(ties,pos)[pos]
            assert skip+int((ties<=end).sum())==b
            ends.append((int(threshold),int(end)))
        return ends

    def covered(self,n,loc,y,x):
        i,j = sorted(map(int,loc))
        d = np.minimum(self.distance(n,i,y,x),self.distance(n,j,y,x))
        idx = y*self.w+x
        return [int(((d<v)|((d==v)&(idx<=e))).sum()) for v,e in self.cut(n,i,j)]

    def clear(self):
        self.one.cache_clear()
        self.cut.cache_clear()
