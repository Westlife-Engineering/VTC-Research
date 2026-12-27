"""Independent pixel check. Brute force entire plane, then exact integers around ties."""
import math
import numpy as np


def reference(pair,side,kind,y,x):
    n=side//14*15
    a,b=map(int,pair)
    point=np.array([[a//n,a%n],[b//n,b%n]])
    center=(point+.5)*(1024/n)-np.array([y,x])*1024/side
    vec=(point[1]-point[0]).astype(float)
    axis=np.sum(vec**2)*math.pi*1024**2>4096*n*n
    unit=vec/np.linalg.norm(vec) if axis else 0*vec
    j=np.arange(1024)+.5
    gy=j*side/1024+y
    gx=j*side/1024+x
    yr=(gy>=0)&(gy<side)
    xr=(gx>=0)&(gx<side)
    if kind=="frame":
        xr=(gx>=28+x)&(gx<side-28+x)
    z=np.full((1024,1024),np.inf)
    for cy,cx in center:
        yy=(j-cy)[:,None]
        xx=(j-cx)[None,:]
        q=yy**2+xx**2-.75*(yy*unit[0]+xx*unit[1])**2
        np.minimum(z,q,out=z)
    z[~yr,:]=np.inf
    z[:,~xr]=np.inf
    cutoff=np.partition(z.ravel(),2047)[2047]
    cand=np.flatnonzero(z.ravel()<=cutoff+1e-6)
    uy,ux=map(int,vec)
    D=math.lcm(2*n,2,side)
    sites=[((2*i+1)*1024*(D//(2*n))-y*1024*(D//side),(2*j+1)*1024*(D//(2*n))-x*1024*(D//side))
           for i,j in point.tolist()]
    def order(t):
        i,j=divmod(t,1024)
        def one(cy,cx):
            h=(2*i+1)*(D//2)-cy
            w=(2*j+1)*(D//2)-cx
            return 4*(uy*uy+ux*ux)*(h*h+w*w)-3*(uy*h+ux*w)**2 if axis else h*h+w*w
        return min(one(*r) for r in sites),t
    return sorted(cand.tolist(),key=order)[:2048]


def exercise(engine,original):
    count=0
    for side in (672,784):
        n=side//14*15
        pairs=[(0,1),(0,n*n-1),(n//2*n+n//2,n//2*n+n//2+35*n+4),
               (n-2,5*n+n-3),(n*n-1,(n-120)*n+n-178)]
        for j,pair in enumerate(pairs):
            from reviewpath.live import style
            np.testing.assert_array_equal(engine(pair,side,"mirror",0,0),
                                          original(pair,n,style(pair,n,"inverse")))
            for name,y,x in (("mirror",0,28),("frame",0,14),("edge",-7,0),("mirror",0,-1)):
                want=reference(pair,side,name,y,x)
                got=engine(pair,side,name,y,x)
                np.testing.assert_array_equal(got,want)
                assert len(set(got))==2048
                count+=1
    return count


def test_full_translation():
    # A one-patch shift translates points by 15 VH bins. Interior coverage is identical.
    side=784
    n=side//14*15
    pair=(n*172+144,n*432+456)
    np.testing.assert_array_equal(reference(pair,side,"mirror",0,0),
                                  reference([i+15 for i in pair],side,"mirror",0,14))
