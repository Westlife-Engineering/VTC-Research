"""D66b. Independent check of coefficients, preference law and paired threshold draws."""
from math import comb
import numpy as np
import pandas as pd
from common import OUT,parent_file,expired,save
from contrast.score import P
from evidence.verify import groups
from validationcost.law import ranklaw
from scorecard import parents,read,table


def both(a,b):
    n11=int((a&b).sum())
    n10=int((a&~b).sum())
    n01=int((~a&b).sum())
    n00=int((~a&~b).sum())
    ways=sum(comb(n11,i)*comb(n10,j)*comb(n01,k)*comb(n00,30-i-j-k)
             for i in (0,1) for j in range(2-i) for k in range(2-i))
    return ways/comb(56,30)


def main():
    fit,score,*jobs=parents()
    cfg=read(fit)
    names=cfg["names"]
    ref=pd.read_csv(parent_file(score,"second-by.csv")).set_index(["product","fold","route","arm"])
    check=0;replay=0;maxerr=0.;rows0=[];bootrows=[]
    matrices={}
    for f,job in enumerate(jobs):
        expired()
        files={}
        for q in P:
            with np.load(parent_file(fit,f"{q}-{f}.npz")) as r:
                files[q]={k:r[k] for k in r.files}
        for p in P:
            data=files[p]
            ids=read(fit,p+".json")
            assert set(ids["fit"]).isdisjoint(ids["normalize"]) and len(set(ids["fit"]))==80
            rows=groups(p)[0][16:]
            tiny=np.array([bool(v["tiny"]) for v in rows])
            normal=np.array([not v["label"] for v in rows])
            ix=slice(16,len(rows)+16)
            with np.load(parent_file(job,p+".npz")) as old:
                for path,key in cfg["routes"].items():
                    train=np.concatenate([files[q][path+".z"][:16] for q in P if p!=q])
                    a=np.r_[train[:,:3],np.sqrt(8)*np.eye(3)]
                    b=np.r_[train[:,3:],np.zeros((3,2))]
                    w=np.linalg.lstsq(a,b,rcond=None)[0]
                    maxerr=max(maxerr,float(abs(w-data[path+".weights"]).max()))
                    assert maxerr<1.e-10
                    check+=1
                    z=data[path+".z"]
                    s=data[path+".scores"]
                    pred=z[:,0]+.5*(z[:,3]+z[:,4])-z[:,:3].clip(-3.,3.)@w.mean(1)
                    np.testing.assert_allclose(pred,s[:,names.index("conditional")],atol=1.e-11,rtol=0)
                    q=old[key+".q"][:,1,1]
                    outcome={}
                    for j,arm in enumerate(names):
                        cut,mass=ranklaw(s[-56:,j],30,2)
                        prob=(s[ix,j,None]>cut)@mass
                        outcome[arm]=prob
                        row=ref.loc[p,f,path,arm]
                        for name,v in (("half",q),("fp",normal),("micro",tiny)):
                            assert abs(row[name]-prob@v)<1.e-9
                            replay+=1
                    if path!="mean392":
                        continue
                    for arm in ("linearPeaks","conditional","first","shift","marginal"):
                        p0,p1=outcome["original"],outcome[arm]
                        old_ix=names.index("original")
                        new_ix=names.index(arm)
                        shared=np.array([both(s[-56:,old_ix]>=i,s[-56:,new_ix]>=j)
                                         for i,j in zip(s[ix,old_ix],s[ix,new_ix])])
                        assert (shared<=np.minimum(p0,p1)+1.e-10).all()
                        assert (shared>=p0+p1-1.-1.e-10).all()
                        for kind,mask in (("tiny",tiny),("normal",normal),("other",~(normal|tiny))):
                            for tail in (False,True):
                                sub=mask&((z[ix,0]>3)==tail)
                                rows0.append(dict(product=p,fold=f,arm=arm,kind=kind,tail=tail,n=sub.sum(),
                                        up=(p1-shared)[sub].sum(),down=(p0-shared)[sub].sum(),
                                        halfup=((p1-shared)*q)[sub].sum(),halfdown=((p0-shared)*q)[sub].sum()))
                        delta=(p1-p0)[:,None]*np.stack([q,tiny,normal],axis=1)
                        matrices.setdefault((p,arm),np.zeros_like(delta))[:]+=delta/8
                    matrices[p,"class"]=np.where(tiny,"tiny",np.where(normal,"normal","large"))
    by=pd.DataFrame(rows0)
    by.to_csv(OUT/"transitions-full.csv",index=False)
    by.groupby(["arm","kind","tail"]).sum(numeric_only=True).drop(columns="fold").div(8).reset_index().to_csv(OUT/"transitions.csv",index=False)
    rng=np.random.default_rng(6601)
    roster=np.concatenate([[p+"."+v for v in matrices[p,"class"]] for p in P])
    boot=np.zeros((4096,len(roster)))
    for key in sorted(set(roster)):
        j=np.flatnonzero(roster==key)
        boot[:,j]=rng.multinomial(len(j),np.full(len(j),1/len(j)),size=len(boot))
    for arm in sorted(by.arm.unique()):
        x=np.concatenate([matrices[p,arm] for p in P])
        for j,label in enumerate(("half","micro","fp")):
            lo,hi=np.quantile(boot@x[:,j],[.025,.975])
            bootrows.append(dict(arm=arm,endpoint=label,delta=x[:,j].sum(),lo=lo,hi=hi))
    table("vs-original.csv",bootrows)
    save("summary.json",dict(inputs=parents(),fits=check,checked=replay,maxerr=maxerr,boot=4096))


if __name__=="__main__":
    main()
