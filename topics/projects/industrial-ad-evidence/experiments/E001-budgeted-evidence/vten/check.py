"""V10b-tests. Direct enumeration and a DINO23d implementation regression."""
import numpy as np
from common import save
from mapfusion.area import pixel_set
from scorecard import parents,read
from vten.geometry import Frame,GEOMS,BUDGETS


def check(frame,n,loc,original=False):
    h,w = frame.h,frame.w
    y,x = np.indices((h,w))
    d = np.minimum(*(frame.distance(n,j,y,x) for j in loc))
    ids = np.arange(h*w).reshape(h,w)
    if original:
        order = pixel_set(loc,n,max(BUDGETS))
    else:
        # Direct physical-center computation plus explicit raster tie order.
        axes = [(2*n*(y+.5)-h*(2*(j//n)+1))**2*frame.sy**2+
                (2*n*(x+.5)-w*(2*(j%n)+1))**2*frame.sx**2 for j in loc]
        assert np.array_equal(d,np.minimum(*axes))
        order = np.lexsort((ids.ravel(),d.ravel()))
    for b,(v,e) in zip(frame.counts,frame.cut(n,*sorted(loc)),strict=True):
        mask = (d<v)|((d==v)&(ids<=e))
        assert mask.sum()==b and mask.ravel()[order[:b]].all()
    return len(frame.counts)


def main():
    assert len(read(parents()[0])["outputs"])==34
    tiny=reg=0
    rng = np.random.default_rng(1042)
    for method in GEOMS:
        for h,w in ((60,60),(40,160),(160,40),(58,81)):
            f = Frame(h,w,method,(1,3,10,40))
            n = 6
            for i in range(n*n):
                for j in range(i+1,n*n):
                    tiny += check(f,n,(i,j))
            f.clear()
        f = Frame(1024,1024,method)
        for n in (20,24,28,48,56,64):
            for centers in ((0,n*n-1),(0,1),tuple(rng.choice(n*n,2,replace=False))):
                reg += check(f,n,centers,True)
        f.clear()
    save("summary.json",dict(source=parents()[0],exhaustive=tiny,original=reg,
         coverage="all distinct pairs on four small frames, two metrics, boundaries and ties, 1024 D23d"))


if __name__=="__main__":
    main()
