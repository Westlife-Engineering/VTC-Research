"""Post-selection annotations in native pixel coordinates; no mask enters point choice."""
import numpy as np
from scipy.ndimage import label,generate_binary_structure,binary_erosion
from scipy.spatial import ConvexHull,QhullError,distance

def ends(ids,h,w):
    # DOSE8's 8-connected main group, >100/1024 of area-equivalent width.
    y,x=np.divmod(ids,w)
    y0,x0=y.min(),x.min()
    yy,xx=y-y0,x-x0
    mask=np.zeros((yy.max()+1,xx.max()+1),bool)
    mask[yy,xx]=True
    groups,_=label(mask,structure=generate_binary_structure(2,2))
    limits=max(int(np.ceil(16*h*w/1024**2)),(len(ids)+19)//20)
    good=np.flatnonzero(np.bincount(groups[yy,xx])>=limits)
    if len(good)!=1: return [],None,0.
    active=groups==good[0]
    by,bx=np.nonzero(active&~binary_erosion(active))
    cloud=np.stack((by,bx),1).astype(float)
    try:
        hull=cloud[np.sort(ConvexHull(cloud).vertices)]
    except QhullError:
        hull=cloud[[0,-1]]
    ds=distance.cdist(hull,hull,"sqeuclidean")
    u,v=np.unravel_index(ds.argmax(),ds.shape)
    vec=hull[v]-hull[u]
    span=np.linalg.norm(vec)
    if not span: return [],None,0.
    axis=vec/span
    cy,cx=np.nonzero(active)
    projected=cy*vec[0]+cx*vec[1]
    projected-=projected.min()
    a=3*projected<=projected.max()
    b=3*projected>=2*projected.max()
    z=(cy+y0)*w+cx+x0
    _,sigma=np.linalg.eigh(np.cov(np.stack([cy,cx],0)))
    std=np.stack([cy,cx],1)@sigma
    sd=std.std(0)
    aspect=sd[-1]/max(sd[0],.5)
    if span<=100*np.sqrt(h*w)/1024 or min(a.sum(),b.sum())<limits:
        return [],axis,aspect
    return [z[a],z[b]],axis,aspect
