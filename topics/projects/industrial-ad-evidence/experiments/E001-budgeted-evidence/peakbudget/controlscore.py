"""D66c. Evaluate all controls without choosing an offset. Average support-specific effects per item."""
from math import comb
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from common import OUT,expired,parent_file,save
from contrast.score import P
from learnallocation.score import files
from peakbudget.fit import features
from scorecard import parents,read,table


def one(data,index,take):
    s=np.stack([data["mean"+str(k)+".s"] for k in (98,392)],1)
    s=(s-s[:16].max(0))/s[:16].std(0)
    q=np.stack([data["mean"+str(k)+".vh"][index,1] for k in (98,392)],1)
    use=take[:-56].astype(float)
    active=use[:,:,None]
    w=np.concatenate([1-active,active],2)
    calib=take[-56:]
    pool=np.where(calib,s[-56:,1,None],s[-56:,0,None])
    x=s[index+16]
    # Number of assigned normal candidates blocking each query.
    ge=(pool[None,:,:,None]>=x[:,None,None,:]).sum(1)
    r1=np.array([comb(56-i,30)/comb(56,30) for i in range(57)])
    r2=r1+np.array([i*comb(56-i,29)/comb(56,30) for i in range(57)])
    p=r2[ge]
    p0=r1[ge]
    alert=(p*w).sum(2)
    mask=data["tiny"][index]
    neg=~data["pos"][index]
    joint=p*q[:,None,:]
    chosen=(w*joint).sum(2)
    pure=(w*q[:,None,:]).sum(2)
    joint_gain=joint[:,:,1]-joint[:,:,0]
    strata=use[mask].mean(0) if mask.any() else np.zeros(w.shape[1])
    gain=(use-strata)*joint_gain
    u=(use-use.mean(0))*joint_gain
    values=dict(k=use,d=np.full_like(use,1/len(index))*calib.sum(0),micro=alert*mask[:,None],fp=alert*neg[:,None],
                picked=use*mask[:,None],norm=use*neg[:,None],half=chosen,pure=pure,
                rc=(p0*w*q[:,None,:]).sum(2),t=((x[:,None,:]>0)*w*q[:,None,:]).sum(2),
                strat=gain,query=u,changed=np.abs(use-use[:,:1]))
    return values


def main():
    model,src,prior,spatial,before,*jobs=parents()
    cfg=read(model)
    names=cfg["names"]
    n=len(names)
    ce=[];stat=[];cohort=[];devices=[]
    for p in P:
        total={}
        for fold,job in enumerate(jobs):
            expired()
            data=files(src,p,fold)
            count=len(data["pos"])
            stem=f"{p}-{fold}"
            sl=slice(16,16+count)
            with np.load(parent_file(before,stem+".npz")) as f:
                raw=f["raw"][sl]
            with np.load(parent_file(job,p+".npz")) as f:
                ij=f["s784.b11.ix"][sl].astype(int)
            yy=ij//112*28+ij%56//2
            with np.load(parent_file(model,stem+".npz")) as f:
                weights=f["weights"]
                scores=f["scores"]
                cuts=f["cuts"]
            x,_=features(raw)
            logits=x@weights.T
            true=logits[np.arange(count)[:,None],yy].mean(1)
            loss=logsumexp(logits,axis=1)-true
            for k in names:
                if k=="entropy":
                    continue
                j=names.index(k)
                for z,m in (("tiny",data["tiny"]),("normal",~data["pos"]),("large",data["pos"]&~data["tiny"])):
                    ce.append(dict(product=p,fold=fold,model=k,kind=z,n=m.sum(),loss=loss[m,j].sum()))
            for h in (0,1):
                with np.load(parent_file(model,stem+f".mean.{h}.npz")) as f:
                    ix=f["ix"]
                    late=np.r_[ix+16,np.arange(len(scores)-56,len(scores))]
                    for mode in ("quota","online"):
                        act=f[mode][16:]
                        if mode=="quota":
                            assert (act[:-56].sum(0)==round(len(ix)/3)).all()
                            assert (act[-56:].sum(0)==19).all()
                        else:
                            np.testing.assert_array_equal(act,scores[late]>cuts)
                        values=one(data,ix,act)
                        for field,v in values.items():
                            total.setdefault((mode,field),np.zeros((count,n)))[ix]+=v/8.
                        for j,name in enumerate(names):
                            stat.append(dict(product=p,fold=fold,model=name,mode=mode,h=h,
                                             **{k:a[:,j].sum() for k,a in values.items()}))
        for i in range(count):
            cohort.append((p,"tiny" if data["tiny"][i] else "normal" if not data["pos"][i] else "large"))
        devices.append(total)
    df=pd.DataFrame(stat)
    df.to_csv(OUT/"controls-full.csv",index=False)
    cols=["mode","model"]
    within=df.drop(columns=["product","h"]).groupby(cols+["fold"]).sum()
    agg=within.groupby(level=cols).mean().reset_index()
    agg["d"]=agg.d/12
    agg.to_csv(OUT/"controls.csv",index=False)
    entropy=pd.DataFrame(ce).groupby(["kind","model"])[["n","loss"]].sum()
    (entropy.loss/entropy.n).unstack(0).reset_index().to_csv(OUT/"logloss.csv",index=False)
    old=pd.read_csv(parent_file(prior,"allocation.csv"))
    for row in agg.to_dict("records"):
        if row["model"] not in ("space","roll01","raw"):
            continue
        arm=row["mode"]+"."+("shuffle" if row["model"]=="roll01" else row["model"])
        test=old[(old["rep"]=="mean")&(old["loc"]=="vh")&(old.plan==arm)].iloc[0]
        for k,v in (("half","R_half"),("k","k"),("strat","strat_gain"),("micro","R_micro"),("fp","R_fp"),("t","T_half")):
            assert abs(row[k]-test[v])<1.e-9
    rng=np.random.default_rng(6601)
    boot=np.zeros((4096,len(cohort)))
    for group in sorted(set(cohort)):
        ix=[i for i,key in enumerate(cohort) if key==group]
        boot[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=len(boot))
    intervals=[]
    for mode in ("quota","online"):
        for field in ("k","half","strat","fp","micro","pure"):
            arr=np.concatenate([d[mode,field] for d in devices])
            for name in ("cyclic","others","every","raw","near","interior","combo","noedge","nohood","edgeonly","entropy","rank"):
                delta=arr[:,0]-(arr[:,1:16].mean(1) if name=="cyclic" else arr[:,names.index(name)])
                lo,hi=np.quantile(boot@delta,[.025,.975])
                intervals.append(dict(mode=mode,field=field,other=name,diff=delta.sum(),lo=lo,hi=hi))
    table("controls-paired.csv",intervals)
    out=[]
    for mode in ("quota","online"):
        s=agg[(agg["mode"]==mode)&(agg.model.isin(cfg["roll"]))]
        for k in ("k","picked","micro","fp","half","strat","t","changed"):
            correct=agg[(agg["mode"]==mode)&(agg.model=="space")].iloc[0][k]
            out.append(dict(mode=mode,key=k,correct=correct,mean=s[k].mean(),minimum=s[k].min(),maximum=s[k].max(),
                            ge=int((s[k]>=correct).sum())))
    table("mismatch.csv",out)
    save("summary.json",dict(inputs=parents(),seed=6601,cohort=len(cohort),models=names,check=36))


if __name__=="__main__":
    main()
