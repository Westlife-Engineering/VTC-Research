"""Equal original-pixel area. Integrate piecewise-constant merged-grid weights exactly."""
from functools import lru_cache
from hashlib import sha256
import numpy as np

SIZE=1024
G=14
SHAPES=((146,146),(73,292),(292,73))  # height, width
TRANSPOSE=(0,2,1)


def seed(uid,arm):
    return int.from_bytes(sha256(f"C13/{arm}/{uid}".encode()).digest()[:8],"little")


def center(win,values,peak):
    # Centre coordinate in pixel-edge units [0,1024] before rounding.
    k = win[[int(np.argmax(values[win]))]] if peak else win
    return (np.mean(np.stack([k//G,k%G]),axis=1)+.5)*SIZE/G


def boxes(c):
    sizes=np.array(SHAPES)
    a=np.floor(c[None]-sizes*.5+.5).astype(int)
    origin=np.clip(a,0,SIZE-sizes)
    return np.concatenate([origin,origin+sizes],axis=1),bool((origin!=a).any())


def weights(x):
    return np.maximum(x.astype(float)-np.median(x.astype(float)),0.).reshape(G,G)**2


def axis(lo,hi):
    # Integer lengths in 1/14-pixel units.
    e=SIZE*np.arange(G+1)
    return np.maximum(0,np.minimum(G*np.asarray(hi)[...,None],e[1:])-np.maximum(G*np.asarray(lo)[...,None],e[:-1]))


def evaluate(heat,rect):
    r,c,u,v=rect.T
    return np.sum((axis(r,u)@heat)*axis(c,v),axis=1)


@lru_cache(None)
def anchors(length):
    k=np.arange(G+1)*SIZE
    floor=k//G
    ceil=(k+G-1)//G
    p=np.unique(np.clip(np.concatenate((floor,ceil,floor-length,ceil-length)),0,SIZE-length))
    return p,axis(p,p+length)


def free(heat):
    # For one side length, the moving integral is linear between any two
    # edge-crossing events. Both endpoints suffice on every integer interval.
    out=[]
    scores=[]
    for h,w in SHAPES:
        a,u=anchors(h)
        b,v=anchors(w)
        values=u@heat@v.T
        i,j=divmod(int(values.argmax()),len(b))
        out.append([a[i],b[j],a[i]+h,b[j]+w])
        scores.append(values[i,j])
    return np.array(out),int(np.argmax(scores))
