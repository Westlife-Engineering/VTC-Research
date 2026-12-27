"""D66b. Learn normal second-position responses across products, fixing both source sites."""
import numpy as np
from common import OUT,expired,parent_file,product_rows,save
from contrast.score import P
from reexpand.stage import Route
from scorecard import parents,read,table

PATHS={"mean392":Route(784,11,3,11,392,"mean").name,"mean98":Route(784,11,3,11,98,"mean").name,
       "dense":Route(784,11).name}
X=("first","hood1","dist")
Y=("second","hood2")


def norm(raw):
    m,s=raw[:16].mean(0),raw[:16].std(0)
    assert np.min(s)>0
    return (raw-m)/s,np.stack([m,s])


def load(job,p):
    meta=read(job,p+".json")
    train=product_rows(p,"trainfit",roles=("trainfit",))["trainfit"]
    assert [r["id"] for r in train]==meta["ids"][:16] and all(not v["label"] for v in train)
    data={}
    with np.load(parent_file(job,p+".npz")) as f:
        for k,arm in PATHS.items():
            ix=f[arm+".ix"]
            s=f[arm+".s"]
            a=f[arm+".near"].astype(float)
            assert a.shape==(len(s),2,9)
            near=a[:,:,[0,1,2,3,5,6,7,8]].mean(2)
            peak=a[:,:,4]
            np.testing.assert_array_equal(s,peak.mean(1))
            assert (peak[:,0]>=peak[:,1]).all()
            y,x=np.divmod(ix.astype(int),56)
            sep=np.hypot(y[:,1]-y[:,0],x[:,1]-x[:,0])*1024/56
            assert (sep>32).all()
            z,params=norm(np.c_[peak[:,0],near[:,0],np.log(sep/32),peak[:,1],near[:,1]])
            data[k]=(z,params,s,peak,near)
    return data,meta["ids"][:16]


def fit(x,y):
    return np.linalg.solve(x.T@x+.1*len(x)*np.eye(x.shape[1]),x.T@y)


def predict(data,w,wshift,short):
    z,params,s,peak,near=data
    a,b,d,c,e=z.T
    x=z[:,:3].clip(-3.,3.)
    y=z[:,3:]
    err=y-x@w
    scaled=err.mean(1)
    out=dict(original=s,first=a,second=c,hood1=b,hood2=e,dist=d,nearer=-d,
             firstNear=a-d,firstFar=a+d,pair=a+c,local=a+b,secondLocal=c+e,
             marginal=a+y.mean(1),conditional=a+scaled,unbounded=a+(y-z[:,:3]@w).mean(1),
             shift=a+(y-x@wshift).mean(1),singleResidual=a+err[:,0],
             noHood=a+c-x[:,[0,2]]@short,
             residual=scaled,linearPeaks=a+c*.5-x[:,0]*w[0].mean())
    for j,k in enumerate(X):
        out["drop"+k]=out["conditional"]+x[:,j]*w[j].mean()
    whole=a+y.mean(1)-x@w.mean(1)
    np.testing.assert_allclose(out["conditional"],whole,rtol=0,atol=1.e-12)
    return out


def main():
    jobs=parents()[:8]
    fits=[]
    for fold,job in enumerate(jobs):
        expired()
        assert read(job)["fold"]==fold
        batch={p:load(job,p) for p in P}
        assert len(set(i for p in P for i in batch[p][1]))==96
        for p in P:
            saved={}
            for path in PATHS:
                train=[batch[q][0][path][0][:16] for q in P if q!=p]
                x=np.concatenate(train)[:,:3]
                y=np.concatenate(train)[:,3:]
                wrong=np.concatenate([np.roll(v[:,3:],1,axis=0) for v in train])
                assert x.shape==(80,3)
                w,shuffle=fit(x,y),fit(x,wrong)
                brief=fit(x[:,[0,2]],y[:,0])
                data=batch[p][0][path]
                out=predict(data,w,shuffle,brief)
                encoded=np.stack(list(out.values()),axis=1)
                assert np.isfinite(encoded).all()
                for j,col in enumerate(Y):
                    fits.append(dict(product=p,fold=fold,route=path,outcome=col,
                                     **dict(zip(X,w[:,j])),fit_mse=np.mean((y[:,j]-x@w[:,j])**2)))
                for key,val in dict(scores=encoded,z=data[0],params=data[1],weights=w,shift=shuffle,brief=brief).items():
                    saved[path+"."+key]=val
            np.savez_compressed(OUT/f"{p}-{fold}.npz",**saved)
        for q in P:
            if fold==0:
                save(q+".json",dict(fit=[i for p in P if p!=q for i in batch[p][1]],normalize=batch[q][1]))
        print(fold,len(fits),flush=True)
    table("regression.csv",fits)
    save("summary.json",dict(inputs=parents(),routes=PATHS,names=list(out),features=X+Y,penalty=.1))


if __name__=="__main__":
    main()
