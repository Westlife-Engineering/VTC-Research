"""DINO26b2. Estimate local displacement in units of the current patch.

Each training example contributes only its target patch. Development
examples expose exactly two selected patches, without target locations.
"""
import numpy as np
from mapfusion.subpixel import SUB
from subpatch.online import DELTA,neighborhoods

N=20
TAPS=(3,9,12)
PENALTY=.10
COORDS=np.stack(np.meshgrid(*([(np.arange(14)+.5)/14-.5]*2),indexing="ij"),-1).reshape(-1,2)


def quantize(value):
    return np.rint(SUB*value.clip(-.5,.5)).astype(int).clip(-(SUB//2),SUB//2)


def average(weights,axes):
    return (weights@axes)/np.maximum(weights.sum(axis=-1,keepdims=True),1.e-12)


def features(src,index,mu,sd):
    ids=src["sites"][:,index]
    size=ids.size
    ix=np.repeat(np.arange(len(ids)),ids.shape[1])
    tab=neighborhoods(N)[ids.flatten()]
    v=(src["field"][ix[:,None],tab].astype(float)-mu)/sd
    center=v[:,4:5]
    med=np.maximum(v-np.median(v,axis=1,keepdims=True),0.)
    warm=np.exp(v-v.max(axis=1,keepdims=True))
    rgb=src["rgb"][:,index].reshape(size,14,14,3).astype(float)
    raw=rgb.reshape(size,-1,3)
    contrast=abs(raw-np.median(raw,axis=1,keepdims=True)).mean(-1)
    gy,gx=np.gradient(rgb,axis=(1,2))
    grad=np.sqrt((gy**2+gx**2).mean(-1)).reshape(size,-1)
    fixed=dict(zero=np.zeros((size,2)),median=average(med,DELTA),warm=average(warm,DELTA),
               abs_center=average(contrast,COORDS),grad_center=average(grad,COORDS))
    views=dict(contrast=contrast,gradient=grad,neighbors=v-center,
               normalized=(v-center)/np.maximum(v.std(-1,keepdims=True),1.e-9))
    for field in ("values","residual"):
        data=src[field][:,index].reshape(size,3,384)
        for i,k in enumerate(TAPS):
            views[field+str(k)]=data[:,i].astype(float)
    return ids,fixed,views


def ridge(x,y,penalty=PENALTY):
    assert x.ndim==2 and len(x)==len(y) and y.ndim==2 and len(y)>1
    mu=x.mean(0)
    sig=x.std(0)
    sig=np.where(sig>1.e-10,sig,1.)
    z=(x-mu)/sig
    center=y.mean(0)
    gram=z.T@z
    gram.flat[::len(gram)+1]+=len(x)*penalty
    b=np.linalg.solve(gram,z.T@(y-center))/sig[:,None]
    return b,center-mu@b


def scramble(y):
    """Cyclically shift base IDs while keeping product, site and shape."""
    u=y.reshape(-1,20,3,2)
    assert len(u) in (8,16)
    return np.roll(u,7 if len(u)==16 else 3,axis=0).reshape(y.shape)


def transfer(sets,target,fold,all_models):
    """Full-source training for real inference. Disjoint templates for simulated testing."""
    outputs={}
    test=sets[target]
    pred=test["test"] if fold is None else test["x"]
    for tag in pred:
        inputs=[];labels=[]
        for name,d in sets.items():
            if name==target:
                continue
            keep=np.ones(len(d["y"]),bool) if fold is None else d["base"]%2!=fold
            active=d["live"][keep]
            a=d["y"][keep]
            inputs.append(d["x"][tag][keep][active])
            labels.append(np.hstack([a,scramble(a)])[active])
        x=np.concatenate(inputs)
        y=np.concatenate(labels)
        b,intercept=ridge(x,y)
        delta=pred[tag]@b+intercept
        outputs[tag]=delta[:,:2]
        outputs[tag+".scramble"]=delta[:,2:]
        if fold is None:
            all_models[tag+".weight"]=b
            all_models[tag+".bias"]=intercept
        else:
            assert np.all(test["base"][test["base"]%2==fold]%2==fold)
    return outputs
