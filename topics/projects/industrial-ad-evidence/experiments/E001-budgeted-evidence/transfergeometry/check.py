"""DINO38b. Independent small-frame exhaustive geometry and D34 regression."""
from math import gcd
import numpy as np
from common import save,expired
from scorecard import parents,read,table
from crossdata.records import CATS,samples,LOCK,V03
from reviewpath.cpu import Review
from transfergeometry.rectangle import Rectangle

def exhaustive(h,w,n,pair,square,mode):
    sy,sx=(w//gcd(h,w),h//gcd(h,w)) if square else (1,1)
    centers=[((2*(j//n)+1)*h*sy,(2*(j%n)+1)*w*sx) for j in pair]
    (y0,x0),(y1,x1)=centers
    u,v=y1-y0,x1-x0
    if mode==2: u,v=-v,u
    z=u*u+v*v
    def cost(y,x):
        if not mode: return 2*z*(x*x+y*y)
        return (u*y+v*x)**2+4*(v*y-u*x)**2
    vals=[]
    for i in range(h*w):
        y,x=divmod(i,w)
        vals.append(min(cost((2*y+1)*n*sy-a,(2*x+1)*n*sx-b) for a,b in centers))
    ix=sorted(range(h*w),key=vals.__getitem__)
    return np.array(ix),np.array([vals[j]/(2*z*4*n*n*sy*sx) for j in ix])

def main():
    manifest,old=parents()
    assert manifest==V03
    sensor=[(samples(p)[1][16]["height"],samples(p)[1][16]["width"]) for p in CATS]
    engine=Rectangle(True)
    original=Review()
    assert read(old)["compiler"]["source"]==original.meta["source"]
    check=[]
    for h,w in ((119,147),(104,416),(130,101)):
        for n in (360,960):
            for a,b in ((0,1),(0,n*n-1),(n*n//2+n//2,n*n//2+n//2+n+14)):
                for square in (False,True):
                    expired()
                    for mode in (0,1,2):
                        ix,r=exhaustive(h,w,n,(a,b),square,mode)
                        m=min(8192,len(ix))
                        i,j=engine(h,w,n,(a,b),square,mode,m)
                        np.testing.assert_array_equal(ix[:m],i)
                        np.testing.assert_allclose(r[:m],j,rtol=4e-16,atol=0)
                        np.testing.assert_array_equal(i,engine(h,w,n,(b,a),square,mode,m)[0])
                        check.append(dict(h=h,w=w,g=n,pair=f"{a}-{b}",square=square,mode=mode,k=m))
    for n in (360,420,720,840):
        for pair in ((0,1),(0,n*n-1),(n*n//2+n//2,n*n//2+n//2+21*n-17)):
            for i,shape in enumerate(("circle","axis","normal")):
                expected=original(pair,n,shape,8192)
                np.testing.assert_array_equal(expected,engine(1024,1024,n,pair,False,i,8192)[0])
                check.append(dict(h=1024,w=1024,g=n,pair=str(pair),square=False,mode=i,k=8192))
    table("cases.csv",check)
    save("summary.json",dict(manifest=LOCK,source=old,compiler=engine.meta,reference=original.meta,
        frames=sensor,cases=len(check),pixels=sum(r["k"] for r in check),mismatches=0))
if __name__=="__main__":
    main()
