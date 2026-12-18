"""Label-free evidence from the four historical maps and a product normal bank."""
import numpy as np

SIDE=24
N=576
CELLS=np.arange(N,dtype=np.int64)
OFF=((1,0),(0,1),(-1,0),(0,-1),(1,1),(-1,-1),(1,-1),(-1,1))
Y=(CELLS//SIDE)[None]+np.array([r for r,_ in OFF])[:,None]
X=(CELLS%SIDE)[None]+np.array([c for _,c in OFF])[:,None]
NEIGHBOR=np.where((Y>=0)&(Y<SIDE)&(X>=0)&(X<SIDE),Y*SIDE+X,N).T
DEGREE=(NEIGHBOR<N).sum(axis=1)
SHIFT=((CELLS//24+12)%24)*24+(CELLS%24+12)%24
BLOCK=CELLS//48*12+(CELLS%24)//2
EPS=1.e-8


def top(x,k):
    """Float64, increasing inside the top-k band for stable reduction."""
    return np.sort(x,axis=-1)[...,-k:].mean(axis=-1)


def center(x,n,axis):
    m=np.median(x[:n],axis=axis,keepdims=True)
    d=np.median(np.abs(x[:n]-m),axis=axis,keepdims=True)
    return m,np.maximum(d,EPS)


def local(x):
    """Mean and maximum in the clipped 3x3 neighborhood, including the center."""
    padded=np.concatenate((x,np.zeros_like(x[...,:1])),axis=-1)
    mean=(padded[...,NEIGHBOR].sum(axis=-1)+x)/(DEGREE+1)
    padded[...,-1]=-np.inf
    peak=np.maximum(padded[...,NEIGHBOR].max(axis=-1),x)
    return (mean+peak)*.5


def features(query,refs):
    """All normalizations, including those of spatial maps, use references only."""
    n=len(refs)
    if (refs.shape!=(n,4,N) or query.shape[1:]!=(4,N) or n<2 or not np.isfinite(query).all()
            or not np.isfinite(refs).all()):
        raise ValueError('invalid references or queries')
    x=np.concatenate([refs[:,1:],query[:,1:]]).astype(np.float64)
    group=top(x,6)
    m,s=center(group,n,0)
    raw=(group-m)/s
    img={str(k)+'x6':group[:,j] for j,k in enumerate((8,16,24))}
    img['joint6']=np.median(raw,axis=1)
    img['mean6']=raw.mean(axis=1)
    img['early6']=raw[:,:2].mean(axis=1)
    img['weak6']=raw.min(axis=1)
    # Reference-relative ranks of the same spatial cell across blocks.
    loc,sd=center(x,n,(0,2))
    z=(x-loc)/sd
    position,spread=center(x,n,0)
    zmix=.5*(z+(x-position)/np.maximum(spread,sd*.5))
    maps=dict(align=np.median(z,axis=1),position=np.median(zmix,axis=1),
              two=z[:,:2].mean(axis=1),mid=x[:,1])
    maps['support']=(maps['align']+.35*local(maps['align']))/1.35
    for k in ('align','two','position','support'):
        u=maps[k]
        for b in (1,6,24):
            img[k+str(b)]=top(u,b)
    return img,{k:u[n:] for k,u in maps.items()}


def above(v,n):
    return np.searchsorted(np.sort(v[:n]),v[n:],side='left')


def utility(orders,raw,k=6,shift=False):
    """Probability that a seed and a uniformly sampled valid neighbor both survive."""
    b,a,t=orders.shape
    if t!=192 or len(raw)!=b or raw.shape[1]!=N:
        raise ValueError('grid or mask')
    ids=np.argsort(-raw,axis=1,kind='stable')[:,:k]
    if shift:
        ids=SHIFT[ids]
    mask=np.zeros((b,a,N+1),dtype=bool)
    np.put_along_axis(mask,orders,True,axis=2)
    center=np.take_along_axis(mask,ids[:,None,:],axis=2)
    neighbor=np.take_along_axis(mask[:,:,:,None],NEIGHBOR[ids][:,None,:,:],axis=2)
    around=neighbor.sum(-1)/DEGREE[ids][:,None,:]
    grid=mask[:,:,:N].reshape(b,a,12,2,12,2).any(axis=(3,5)).mean(axis=(2,3))
    return dict(core=center.mean(-1),ring=(center*around).mean(-1),outside=around.mean(-1),grid=grid)


def normal_properties(normal,anchor):
    avg=normal.mean(0)
    sorted_x=np.sort(normal,axis=0)
    w1=np.mean(np.abs(sorted_x-sorted_x[:,[anchor]]),axis=0)
    return avg,w1


def winner(score,priority):
    cols=np.asarray(priority)
    return cols[np.argmax(score[:,cols],axis=1)]
