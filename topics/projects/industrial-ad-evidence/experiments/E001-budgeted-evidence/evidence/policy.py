"""H02. First-stage observations, cross-product teachers, and test-time priorities.

Features depend only on one 392-square scan and the first 16 training normals.
The held-out *development product* does not contribute to fitting the supervised
scorer or its online cut. Neither tiny flags nor hidden controls train it.
"""
from dataclasses import dataclass
import numpy as np
from common import PRODUCTS,EXPAND,sha
from evidence.verify import load_map
from windows.simulate import load as load_window
from vision.analyze import reduce

P=PRODUCTS+EXPAND
TRAIN=16
RATES=(.25,.5)
TARGETS=("utility","risk","motion","rescue","shuffle","normal_gain")
RIDGE=.2


def standard(s):
    z=np.asarray(s,dtype=np.float64)
    return (z-z[:TRAIN].mean(0))/np.maximum(z[:TRAIN].std(0),1e-8)


def decision_features(x,y):
    """x=16, y=20. All map values are read before an upgrade."""
    assert x.shape==y.shape and x.shape[1]==196 and np.isfinite(x).all() and np.isfinite(y).all()
    features=[]
    for v in (x,y):
        cube=v.astype(np.float64).reshape(-1,14,14)
        sq=np.lib.stride_tricks.sliding_window_view(cube,(2,2),axis=(1,2))
        native=np.sort(v.astype(np.float64),axis=-1)[:,::-1]
        m=np.median(native,axis=1)
        top=native[:,:2].mean(1)
        features.extend([top,native[:,0]-native[:,1],top-m,top-native[:,2:8].mean(1),m,
                         np.std(native,axis=1),sq.mean((-2,-1)).max((1,2)),native[:,20:60].mean(1)])
    a=standard(reduce(x,2))
    b=standard(reduce(y,2))
    left=np.argsort(-x,axis=1,kind="stable")[:,:4]
    right=np.argsort(-y,axis=1,kind="stable")[:,:4]
    i,j=left[:,0],right[:,0]
    features.extend([np.abs(a-b),np.minimum(a,b),np.maximum(a,b),
                     abs(i//14-j//14)+abs(i%14-j%14),
                     (left[:,:,None]==right[:,None,:]).sum((1,2)).astype(float),
                     np.take_along_axis(x,right,axis=1).mean(1),np.take_along_axis(y,left,axis=1).mean(1)])
    return np.clip(standard(np.stack(features,axis=1)),-6,6)


@dataclass
class Product:
    name:str
    rows:list
    hidden:list
    group:dict
    x:np.ndarray
    a:np.ndarray
    b:np.ndarray
    c:np.ndarray

    @property
    def fit(self):
        return slice(0,TRAIN)

    @property
    def dev(self):
        return slice(TRAIN,len(self.rows))

    @property
    def hid(self):
        return slice(len(self.rows),len(self.b))

    def target(self,name):
        return {"b16":self.a,"b20":self.b,"two":.5*(self.a+self.b),"large":self.c}[name]

    def matrices(self,start):
        first=self.target(start)
        end=.5*(first+self.c)
        bound=max(first[self.fit])
        margin=first-bound
        features=np.c_[self.x,np.clip(margin,-6,6),np.minimum(abs(margin),6),margin>0,
                       np.exp(-.5*margin**2),np.clip(first,-5,5)**2/5]
        return first,end,features


def products(early,late):
    ds={}
    for p in P:
        name,s,rows,h,g,arms,a=load_map(early[p]["392"])
        name2,rows2,h2,_,_,_,b=load_window(late[p])
        assert name==name2==p and rows+h==rows2+h2 and s==392
        assert g["nfit"]==TRAIN and all(r["width"]==r["height"]==1024 for r in rows+h)
        first=[a[:,arms.index(f"{k}.raw.eight")] for k in (16,20)]
        X=decision_features(*first)
        scores=[standard(reduce(u,2)) for u in first]+[standard(reduce(b[23],6))]
        assert all(np.isfinite(v).all() for v in [X,*scores])
        ds[p]=Product(p,rows,h,g,X,*scores)
    return ds


def teachers(d,start):
    first,end,_=d.matrices(start)
    # Compare reversible soft alarms, each to its own training-normal boundary.
    r=d.dev
    y=np.array([t["label"] for t in d.rows[r]],dtype=float)
    assert set(y)=={0.,1.}
    prob=lambda z:1/(1+np.exp(-np.clip(2*(z[r]-max(z[d.fit])),-30,30)))
    marginal=prob(end)-prob(first)
    u=(y-2*(1-y))*marginal
    rng=np.random.default_rng(int(sha(("H02/"+d.name).encode())[:8],16))
    return dict(utility=u,risk=y,motion=abs(end[r]-first[r]),rescue=y*marginal,
                shuffle=rng.permutation(u),normal_gain=-(1-y)*marginal)


def ridge(x,y,weight):
    """One fixed-capacity multi-target linear model, no test-product data."""
    w=weight/weight.sum()
    center=w@x
    out=w@y
    scale=np.maximum(np.sqrt(w@((x-center)**2)),1.e-8)
    v=(x-center)/scale
    coef=np.linalg.solve((v.T*w)@v+RIDGE*np.eye(v.shape[1]),(v.T*w)@(y-out))
    return center,scale,out,coef


def fit(ds,test,start):
    train=[d for p,d in ds.items() if p!=test]
    assert len(train)==5 and test not in {d.name for d in train}
    sets=[];data=[];labels=[];mass=[]
    for d in train:
        _,_,features=d.matrices(start)
        inputs=features[d.dev]
        y=teachers(d,start)
        sets.append(d.name)
        data.append(inputs)
        labels.append(np.stack([y[t] for t in TARGETS],axis=1))
        mass.append(np.ones(len(inputs))/len(inputs))
    x,y,w=map(np.concatenate,(data,labels,mass))
    intercept,scale,avg,beta=ridge(x,y,w)
    predict=lambda v:(v-intercept)/scale@beta+avg
    z=predict(x)
    first,end,v=ds[test].matrices(start)
    held=predict(v)
    scores={name:held[:,j] for j,name in enumerate(TARGETS)}
    # Scalar heuristics use identical acquisition information. No test labels.
    scores["high"]=first
    scores["boundary"]=-abs(first-max(first[:TRAIN]))
    scores["uncertain"]=-abs(first-1)
    scores["discord"]=abs(ds[test].a-ds[test].b)
    def other_scores(prod,name):
        m=prod.target(start)
        return {"high":m,"boundary":-abs(m-max(m[:TRAIN])),"uncertain":-abs(m-1),"discord":abs(prod.a-prod.b)}[name]
    cuts={}
    for key in scores:
        src=z[:,TARGETS.index(key)] if key in TARGETS else np.concatenate([other_scores(d,key)[d.dev] for d in train])
        # Unweighted quantile taken only from the other five product queries.
        # Online callers compare against this fixed cut, one image at a time.
        cuts[key]={q:float(np.quantile(src,1-q)) for q in RATES}
    state=dict(train=sets,n=len(x),center=intercept.tolist(),scale=scale.tolist(),mean=avg.tolist(),
               coefficients=beta.tolist(),targets=TARGETS,cuts=cuts,penalty=RIDGE)
    return scores,state


def batch_calls(d,s,rate):
    """Offline analysis. Allocate independently within each role, never split by label."""
    choose=np.zeros(len(s),bool)
    for part in (d.fit,d.dev,d.hid):
        m=len(s[part])
        ids=np.argsort(-s[part],kind="stable")[:int(round(m*rate))]
        choose[part][ids]=True
    return choose
