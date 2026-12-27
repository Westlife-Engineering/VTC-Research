"""Spatial teacher on training normals only. Compile all assignments before examining development labels."""
import numpy as np
from scipy.ndimage import uniform_filter,maximum_filter
from scipy.special import softmax,logsumexp
from common import OUT,expired,parent_file,save,sha
from contrast.score import P
from scorecard import parents,read,table

MODELS=("space","shuffle","temperature","raw","uniform")
NAMES=MODELS[:-1]+("maximum","reverse")
COEF=("z","logrank","mean","localmax","residual","edge")


def features(z):
    grid=z.reshape(-1,28,28)
    center=uniform_filter(grid,size=(1,3,3),mode="nearest")
    high=maximum_filter(grid,size=(1,3,3),mode="nearest")
    rank=np.argsort(np.argsort(-z,axis=1,kind="stable"),axis=1)
    edge=np.ones_like(grid)
    edge[:,1:-1,1:-1]=0
    x=np.stack([grid,-np.log1p(rank).reshape(grid.shape),center,high,abs(grid-center),edge],3)
    x=x.reshape(len(z),784,-1)
    x=(x-x.mean(1,keepdims=True))/np.maximum(x.std(1,keepdims=True),1.e-8)
    return x,rank


def teacher(a,y,d):
    x=np.ascontiguousarray(a[:,:,:d]).reshape(-1,d)
    n=len(y)
    moment=a[np.arange(n)[:,None],y,:d].mean((0,1))
    def loss(w):
        z=(x@w).reshape(n,784)
        lse=logsumexp(z,axis=1)
        value=lse.mean()-moment@w+.05*(w@w)
        gradient=x.T@np.exp(z-lse[:,None]).ravel()/n-moment+.1*w
        return value,gradient
    w=np.zeros(d)
    for step in range(80):
        val,grad=loss(w)
        gn=float(np.max(abs(grad)))
        if gn<1.e-7:
            return np.pad(w,(0,a.shape[-1]-d)),step,gn
        pr=softmax((x@w).reshape(n,784),axis=1)
        mean=np.einsum("ij,ijk->ik",pr,x.reshape(n,784,d))
        h=(x.T@(pr.reshape(-1,1)*x)-mean.T@mean)/n+.1*np.eye(d)
        direction=np.linalg.solve(h,grad)
        for j in range(36):
            u=w-direction*(.5**j)
            if loss(u)[0]<=val-.0001*(.5**j)*(grad@direction)+1.e-14:
                w=u
                break
        else:
            raise ArithmeticError((step,gn))
    raise ArithmeticError(("gradient",gn))


def assign(v,m,ids):
    index=np.lexsort((ids,-v))
    take=np.zeros(len(v),bool)
    take[index[:m]]=True
    return take


def main():
    job=parents()[0]
    logs=[]
    for f in range(8):
        expired()
        data={}
        for q in P:
            with np.load(parent_file(job,f"{q}-{f}.npz")) as b:
                raw=b["raw"]
                data[q]=(*features(raw),b["peaks"],raw.max(1))
        for p in P:
            train=[q for q in P if q!=p]
            xx=np.concatenate([data[q][0][:16] for q in train])
            yy=np.concatenate([data[q][2] for q in train])
            shuf=np.concatenate([np.roll(data[q][2],1,axis=0) for q in train])
            assert len(yy)==len(xx)==len(shuf)==80
            coeff=[]
            for key,y,k in (("space",yy,6),("shuffle",shuf,6),("temperature",yy,1)):
                w,it,gn=teacher(xx,y,k)
                coeff.append(w)
                logs.append(dict(product=p,fold=f,model=key,iterations=it,norm=gn,**dict(zip(COEF,w))))
            w=np.stack(coeff+[np.eye(6)[0],np.zeros(6)])
            x,rank,_,maximum=data[p]
            pr=softmax(x@w.T,axis=1)
            band=(rank>=98)&(rank<392)
            mass=(pr*band[:,:,None]).sum(1)
            np.testing.assert_allclose(mass[:,-1],294/784,rtol=0,atol=1.e-12)
            scores=np.c_[mass[:,:4],maximum,-mass[:,0]]
            assert np.isfinite(scores).all()
            cuts=np.sort(scores[:16],axis=0)[-5]
            groups=read(job,p+".json")
            ids=groups["ids"]
            assert len(pr)==16+len(ids)+56
            teachers=[item for q in train for item in read(job,q+".json")["train"]]
            assert len(set(teachers))==80 and set(teachers).isdisjoint(groups["train"]+[v["id"] for v in ids])
            if not f:
                save(p+".json",dict(train=teachers,hold=groups["train"]+[v["id"] for v in ids]))
            np.savez_compressed(OUT/f"{p}-{f}.predict.npz",weights=w,prob=pr,mass=mass,scores=scores,cuts=cuts)
            for half in (0,1):
                ix=np.array([i for i,r in enumerate(ids) if r["half"]==half])
                sel=np.r_[np.arange(16),ix+16,np.arange(len(x)-56,len(x))]
                show=scores[sel]
                quota=np.zeros_like(show,dtype=bool)
                tie=np.array([sha(("D50/tie/"+str(ids[i]["group"])).encode()) for i in ix])
                key56=np.array([sha(("D50/n/"+str(i)).encode()) for i in range(56)])
                for j,m in enumerate(show.T):
                    quota[16:-56,j]=assign(m[16:-56],round(len(ix)/3),tie)
                    quota[-56:,j]=assign(m[-56:],19,key56)
                online=show>cuts
                high4=maximum[sel]>np.sort(maximum[:16])[-4]
                for rep in ("mean","phase"):
                    np.savez_compressed(OUT/f"{p}-{f}.{rep}.{half}.npz",ix=ix,quota=quota,online=online,high4=high4)
        print(f,len(logs),flush=True)
    table("coefficients.csv",logs)
    save("summary.json",dict(inputs=parents(),source=read(job)["source"],models=MODELS,names=NAMES,
                             fields=COEF,count=len(logs),penalty=.05))


if __name__=="__main__":
    main()
