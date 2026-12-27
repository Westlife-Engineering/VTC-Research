"""C16. Matched area reports, using no labels or masks."""
import numpy as np
from semanticpair.dino_box import SIZE,anchor,shapes,mass,points
from mapfusion.area import pixel_set

AREAS=(2048,8192,10000)
VIEWS=("280b12","shape50","784b12f")


def types(area):
    if area==10000:
        return shapes(100)
    s={2048:32,8192:64}[area]
    return ((s,2*s),(2*s,s))


def best(z,area):
    value=-np.inf
    for h,w in types(area):
        y,u=anchor(len(z),h)
        x,v=anchor(len(z),w)
        a=u@z@v.T
        i,j=divmod(int(a.argmax()),len(x))
        if a[i,j]>value:
            b=np.array([y[i],x[j],y[i]+h,x[j]+w])
            value=a[i,j]
    return b,float(value)


def box(c,h,w):
    s=np.array([h,w])
    low=np.clip(np.floor(c+.5-s*.5).astype(int),0,SIZE-s)
    return np.r_[low,low+s]


def paired_box(p,area):
    menu=types(area)
    r=np.stack([box(p.mean(0),h,w) for h,w in menu])
    fits=((p[None]>=r[:,None,:2])&(p[None]<r[:,None,2:])).all((1,2))
    ratio=np.max(np.abs(p[1]-p[0])/np.asarray(menu),axis=1)
    i=0 if area==10000 and fits[0] else int(np.where(fits if fits.any() else True,ratio,np.inf).argmin())
    return r[i],bool(fits[i])


def pixel_weights(z,ids):
    # Original pixel edges, not point sampling. One pixel intersects at most 2x2 cells.
    n=len(z)
    y,x=np.divmod(ids,SIZE)
    def grid(v):
        j,r=np.divmod(v*n,SIZE)
        q=np.minimum(SIZE-r,n)
        return ((j,q),(np.minimum(j+1,n-1),n-q))
    return sum(z[a,b]*u*v for a,u in grid(y) for b,v in grid(x))


def pixels(centers,n):
    vh,zero=np.array(centers["VH"]),np.array(centers["zero"])
    return {k:pixel_set(v,n,max(AREAS)) for k,v in {
        "one":np.repeat(vh[0],2),"twin":vh,"zero":zero}.items()}


def proposal(x,centers,n):
    m=mass(x)
    q=np.maximum(x.astype(float)-x.max()*.25,0.)**2
    p=points(np.asarray(centers["VH"]),n)
    ids=pixels(centers,n)
    scores={k:pixel_weights(q,v).cumsum() for k,v in ids.items()}
    results={}
    for area in AREAS:
        menu=types(area)
        rect,fit=paired_box(p,area)
        a,val=best(q,area)
        b,_=best(m,area)
        rects=dict(first=box(p[0],*menu[0]),turn=box(p[0],*menu[1]),
                   middle=rect,safe=rect if fit else box(p[0],*menu[0]),median=b,p25=a)
        assert all(np.prod(t[2:]-t[:2])==area for t in rects.values())
        inc=((p>=a[:2])&(p<a[2:])).all(1)
        scores_here={k:float(v[area-1]) for k,v in scores.items()}
        scores_here["p25"]=val
        choice="p25" if val>scores_here["twin"] else "twin"
        best_point="one" if scores_here["one"]>scores_here["twin"] else "twin"
        results[area]=dict(rects={k:v.tolist() for k,v in rects.items()},fit=fit,
          contains=inc.tolist(),strength=scores_here,choose=choice,point=best_point,
          margin=(val-scores_here["twin"])/max(val,scores_here["twin"],1.e-15))
    return dict(n=n,centers=centers,report=results),ids
