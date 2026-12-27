"""NN02. One gate per image, using only 392-square visual statistics and question kind."""
import numpy as np

TASKS=("class","loc","describe","reason")
ALPHA=.2
GRID=np.arange(196).reshape(7,2,7,2).transpose(0,2,1,3).reshape(49,4)


def gap(scores,truth):
    x=np.asarray(scores,dtype=float)
    assert len(x)==4 and 0<=truth<4 and np.isfinite(x).all()
    return x[truth]-np.delete(x,truth).mean()


def stats(z,plan):
    z=np.asarray(z,dtype=float)
    assert z.shape==(196,) and np.isfinite(z).all() and z.mean()>0
    h=np.array(plan["hot"])
    c=np.ravel(plan["coarse"])
    assert len(h)==4 and len(c)==16 and len(set(h)|set(c))==20
    tiles=np.sort(z[GRID],axis=1)
    peak=tiles[:,-1]
    # Relative to this image's own peak mass. No scale mixing across towers.
    mass=peak.sum()
    a=peak[h].sum()
    b=peak[c].sum()
    coords=np.stack([h%7,h//7],axis=1)/3-1
    means=coords.mean(0)
    spatial=[*means,np.square(coords).sum(1).mean(),coords.var(0).sum()]
    return np.array([peak.max()/mass,a/mass,b/mass,tiles[h,-2].sum()/a,*spatial])


def design(x,t,position=False):
    a=x[:,4:] if position else x
    task=(t[:,None]==np.array(TASKS)).astype(float)
    assert (task.sum(1)==1).all()
    return np.column_stack([a,task,task*a[:,0:1],task*a[:,1:2]])


def predict(x,y,z):
    assert len(x)==len(y)>1 and x.shape[1]==z.shape[1]
    center=x.mean(0)
    std=x.std(0)
    std[std<1.e-12]=1
    a=(x-center)/std
    b=np.linalg.solve(a.T@a+ALPHA*len(x)*np.eye(a.shape[1]),a.T@(y-y.mean()))/std
    offset=y.mean()-center@b
    return z@b+offset,dict(beta=b.tolist(),intercept=float(offset))


def train(x,t,y,z,u,mode):
    if mode=="omit":
        pred=np.zeros(len(z))
        fits={}
        for k in TASKS:
            use=t!=k
            pred[u==k],fits[k]=predict(x[use],y[use],z[u==k])
        return pred,fits
    assert mode in ("all","position")
    return predict(design(x,t,mode=="position"),y,design(z,u,mode=="position"))


def half(pred,group,tie):
    take=np.zeros(len(pred),bool)
    assert np.isfinite(pred).all()
    for k in sorted(set(group)):
        ix=np.flatnonzero(group==k)
        assert len(ix)%2==0 and len(set(tie[ix]))==len(ix)
        rank=np.lexsort((tie[ix],-pred[ix]))
        take[ix[rank[:len(ix)//2]]]=True
    return take


def expected(group,take):
    p=np.zeros(len(take))
    for k in sorted(set(group)):
        ix=group==k
        p[ix]=take[ix].mean()
    return p
