"""C13d. Maxima of moving rectangle integrals, retaining all integer plateau multiplicities."""
from functools import lru_cache
import json
import numpy as np
from common import PRODUCTS,EXPAND,OUT,parent_file,read_jsonl,save,expired
from scorecard import parents,read
from semanticpair.box import anchors,weights,SIZE,G,TRANSPOSE

SIDES=(50,72,100,146,200)


def shapes(s):
    return ((s,s),(s//2,2*s),(2*s,s//2))


@lru_cache(None)
def spans(length):
    pts,_=anchors(length)
    j=np.arange(len(pts))
    i=np.flatnonzero(np.diff(pts)>1)
    lo=np.r_[pts,pts[i]+1]
    hi=np.r_[pts,pts[i+1]-1]
    assert int((hi-lo+1).sum())==SIZE-length+1
    return np.r_[j,i],np.r_[j,i+1],lo,hi


def nearest(pts,ideal):
    a,b,lo,hi=pts
    v=np.clip(np.ceil(ideal-.5).astype(int),lo,hi)
    return v,(v-ideal)**2,hi-lo+1


def maxima(z,h,w,centre):
    row,m=anchors(h)
    col,n=anchors(w)
    q=m@z@n.T
    i,j=divmod(int(q.argmax()),len(col))
    v=q[i,j]
    best=q>=v-1.e-12*abs(v)
    # Partition every integer origin into vertices, open edges, open faces.
    # An open face is a plateau only if all its corners are maxima.
    r=spans(h)
    c=spans(w)
    ok=best[r[0]] & best[r[1]]
    ok=ok[:,c[0]] & ok[:,c[1]]
    y,dy,ny=nearest(r,centre[0]-h/2)
    x,dx,nx=nearest(c,centre[1]-w/2)
    count=int(np.sum(ok*ny[:,None]*nx))
    assert count>0
    iy,ix=np.unravel_index(np.argmin(np.where(ok,dy[:,None]+dx,np.inf)),ok.shape)
    def rect(y,x):
        return [int(y),int(x),int(y+h),int(x+w)]
    return rect(row[i],col[j]),rect(y[iy],x[ix]),count,float(v/(G*G*h*w))


def resize(box,shape):
    b=np.asarray(box)
    hw=np.array(shape)
    lo=np.floor((b[:2]+b[2:]-hw)*.5+.5).astype(int)
    lo=np.clip(lo,0,SIZE-hw)
    return np.r_[lo,lo+hw].tolist()


def propose(s,z,centre,reference=None):
    lengths=shapes(s)
    q=[maxima(z,h,w,centre) for h,w in lengths]
    boxes,nearests,counts,val=map(list,zip(*q))
    k=int(np.argmax(val))
    a,b,c=val
    assert max(val)>0
    # Original floating choice; stable alternative preferences among within-1% shapes.
    def prefer(t):
        return next(i for i in t if val[i]>=.99*max(val))
    coords=dict(QS=boxes[0],AD=boxes[k],AT=resize(boxes[k],lengths[TRANSPOSE[k]]),
        AS=resize(boxes[k],lengths[0]),QD=resize(boxes[0],lengths[k]),
        QS_nearest=nearests[0],AD_nearest=nearests[k],wide=boxes[1],tall=boxes[2],
        prefer_square=boxes[prefer((0,1,2))],prefer_wide=boxes[prefer((1,2,0))],
        prefer_tall=boxes[prefer((2,1,0))])
    if reference is None:
        assert s==146
        old,large=k,coords
    else:
        old,large=reference["k"],reference["coords"]
    coords.update(shrink_QS=resize(large["QS"],lengths[0]),shrink_AD=resize(large["AD"],lengths[old]),
        shrink_AS=resize(large["AD"],lengths[0]),shrink_retune=boxes[old],
        shape_here=resize(large["AD"],lengths[k]))
    coord=np.array(list(coords.values()))
    assert coord.min()>=0 and coord.max()<=SIZE and np.all(np.prod(coord[:,2:]-coord[:,:2],axis=1)==s*s)
    return dict(s=s,k=k,old=old,counts=counts,val=val,coords=coords,
        flat_ratio=(max(val)-sorted(val)[-2])/max(val),
        orient_margin=(b-c)/max(b,c),square_margin=(max(b,c)-a)/max(val))


def main():
    source=parents()[0]
    prior=read(source)
    x={r["id"]:r for r in read_jsonl(parent_file(source,"predictions.jsonl"))}
    n=0
    with (OUT/"predictions.jsonl").open("x") as f:
        for p,run in zip(PRODUCTS+EXPAND,read(prior["source"])["sources"],strict=True):
            expired()
            cfg=read(run,"protocol.json")
            data=np.load(parent_file(run,"maps.npy"),allow_pickle=False)
            for i,uid in enumerate(cfg["ids"]):
                if uid not in x:
                    continue
                r=x.pop(uid)
                z=weights(data[i,cfg["channels"].index("20.raw.eight")])
                centre=(np.array(divmod(int(z.argmax()),G))+.5)*SIZE/G
                large=propose(146,z,centre)
                assert r["product"]==p and large["k"]==r["k"]
                assert large["coords"]["QS"]==r["centres"]["Q"][0] and large["coords"]["AD"]==r["centres"]["A"][r["k"]]
                for s in SIDES:
                    rec=large if s==146 else propose(s,z,centre,large)
                    print(json.dumps(dict(product=p,id=uid,**rec),allow_nan=False),file=f)
                    n+=1
    assert n==506*len(SIDES) and not x
    save("summary.json",dict(n=n,source=source,sides=SIDES,tolerance=1.e-12,
          scale="Area in original pixels. Normalized mean weight per cell on intersection.",
          baseline="All 146-square anchors and joint solutions verified."))
if __name__=="__main__":
    main()
