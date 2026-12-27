"""C14. DINO and 3B under identical original-frame budgets, with no new model call."""
from functools import lru_cache
import numpy as np
from semanticpair.area import shapes
from semanticpair.box import SIZE,TRANSPOSE

SIDES=(46,100,146)
NAMES=("Q392","D336","D392","D588","D784")
MENU=("Q392","D336","D784")


def axis(g,lo,hi):
    edge=SIZE*np.arange(g+1)
    return np.maximum(0,np.minimum(g*np.asarray(hi)[...,None],edge[1:])-np.maximum(g*np.asarray(lo)[...,None],edge[:-1]))


@lru_cache(None)
def anchor(g,length):
    pts=np.arange(g+1)*SIZE
    a,b=pts//g,(pts+g-1)//g
    ix=np.unique(np.clip(np.r_[a,b,a-length,b-length],0,SIZE-length))
    return ix,axis(g,ix,ix+length).astype(float)


def integrate(z,rect):
    g=len(z)
    y,x,h,w=rect.T
    return ((axis(g,y,h)@z)*axis(g,x,w)).sum(1)


def mass(d):
    v=d.astype(float)
    return np.maximum(v-np.median(v),0.)**2


def optimal(z,side,square_only=False):
    g=len(z)
    r=[]
    s=[]
    ties=[]
    for height,width in shapes(side)[:1 if square_only else 3]:
        y,u=anchor(g,height)
        x,v=anchor(g,width)
        b=u@z@v.T
        i,j=divmod(int(b.argmax()),len(x))
        r.append([y[i],x[j],y[i]+height,x[j]+width])
        s.append(b[i,j])
        ties.append(int((b>=b[i,j]*(1-1e-12)).sum()))
    return np.array(r),int(np.argmax(s)),ties


def places(c,side):
    size=np.array(shapes(side))
    lo=np.clip(np.floor(c+.5-size*.5).astype(int),0,SIZE-size)
    return np.c_[lo,lo+size]


def points(ids,g):
    return (np.array(divmod(ids,g)).T+.5)*(SIZE/g)


def paired(x):
    g=len(x)
    a=int(x.argmax())
    dx=np.arange(g)-a%g
    dy=np.arange(g)-a//g
    b=int(np.where((dx[None,:]**2+dy[:,None]**2)*SIZE**2>(32*g)**2,x,-np.inf).argmax())
    return np.array([a,b])


def peak_menu(p,side):
    first=places(p[0],side)
    middle=places(p.mean(0),side)
    # Smallest maximum normalized coordinate extent. Prefer a square when it already fits.
    ratio=np.max(np.abs(p[0]-p[1])/np.array(shapes(side)),axis=1)
    inside=((p[None]>=middle[:,None,:2])&(p[None]<middle[:,None,2:])).all((1,2))
    shape=0 if inside[0] else int(np.where(inside if inside.any() else True,ratio,np.inf).argmin())
    chosen=middle[shape]
    return first,middle,shape,bool(inside[shape])


def solve(x,p,side,menu):
    v=x.astype(float)
    z=mass(x)
    peak,mid,k,ok=peak_menu(p,side)
    q,i,ties=optimal(z,side)
    raw,j,_=optimal(v,side)
    c=(q[i,:2]+q[i,2:])*.5
    variants=places(c,side)
    # All shared candidates are drawn from peak positions alone.
    common=integrate(z,menu)
    sq=menu[::3]
    out=dict(peak=peak[0],peakD=peak[int(integrate(z,peak).argmax())],
             mid=mid[0],hull=mid[k],safe=mid[k] if ok else peak[0],
             QS=q[0],AD=q[i],AS=variants[0],AT=variants[TRANSPOSE[i]],
             rawS=raw[0],rawD=raw[j],menuS=sq[int(common[::3].argmax())],menuD=menu[int(common.argmax())])
    return dict(rect={k:v.tolist() for k,v in out.items()},k=i,peaks_fit=ok,
                all_ties=ties,selected=int(common.argmax()),pair_shape=k)


def common_menu(points_by,side):
    return np.vstack([a for name in MENU for a in peak_menu(points_by[name],side)[:2]])
