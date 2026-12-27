"""D50a. Independent coefficient and event replay. Resampling keeps fits and actions fixed."""
from itertools import combinations
from math import comb
import numpy as np
import pandas as pd
from common import OUT,expired,parent_file,read_jsonl,save,sha
from contrast.score import P
from evidence.verify import groups
from learnallocation.fit import NAMES
from learnallocation.prepare import REPS
from scorecard import parents,read,table,dump_metrics,metric

PLANS=("quota.other.signed","quota.other.risk","quota.other.tiny","quota.same.signed",
       "quota.other.abnormal","quota.maximum","quota.same.tiny","online.other.signed","online.other.tiny","online.high4")
COMPARE=[(k,v) for k in PLANS for v in ("fixed.196","fixed.392","query","strat")]+[
   ("quota.other.signed","quota.other.risk"),("quota.other.signed","quota.other.tiny"),
   ("quota.same.signed","quota.other.signed"),("quota.other.tiny","quota.maximum"),
   ("quota.other.tiny","quota.other.abnormal"),("online.other.tiny","online.high4")]


def load(source,filename):
    with np.load(parent_file(source,filename)) as f:
        return {k:f[k] for k in f}


def labels(d,rep):
    picks=[]
    for width in ("98","392"):
        prefix=rep+width
        raw=d[prefix+".s"]
        hit=(raw[16:-56]>raw[:16].max())*d[prefix+".center"][:,1]
        picks.append(hit)
    low,high=picks
    return np.column_stack((high-low,d[rep+"392.center"][:,1]-d[rep+"98.center"][:,1],
                d["tiny"]-low,d["pos"],d["tiny"]))


def check_ridge(U,Y,w):
    x=np.column_stack([U,np.ones(len(U))])
    a=np.eye(x.shape[1])*np.sqrt(.1*len(x))
    a[-1,-1]=0
    b=np.zeros((len(a),Y.shape[1]))
    sol=np.linalg.lstsq(np.vstack([x,a]),np.vstack([Y,b]),rcond=None)[0]
    np.testing.assert_allclose(sol,w,rtol=1.e-9,atol=1.e-10)


def prob(a,bank,r):
    # Uniformly choose 30. Exactly j of d blockers are included with j < r.
    ways=[sum(comb(i,j)*comb(56-i,30-j) for j in range(r))/comb(56,30) for i in range(57)]
    return np.take(ways,56-np.searchsorted(np.sort(bank),a,side="left"))


def scoring(d,rep,idx,act,name,tables):
    n=len(idx)
    fixed=name.startswith("fixed")
    if fixed:
        a,b=[rep+name.split(".")[1]]*2
    else:
        a,b=rep+"98",rep+"392"
    raw=np.stack([d[k+".s"] for k in (a,b)],1)
    xy=(raw[16:]-raw[:16].max(0))/raw[:16].std(0)
    pool=np.where(act[n:],xy[-56:,1],xy[-56:,0])
    use=act[:n]
    xy=xy[idx]
    m=d["tiny"][idx]
    pos=d["pos"][idx]
    pp=prob(xy,pool,2)
    sub=prob(xy,pool,1)
    pick=lambda x:np.where(use,x[:,1],x[:,0])
    base=dict(R_micro=pick(pp)*m,R_fp=pick(pp)*~pos)
    strat=np.array([use[mask].mean() if mask.any() else 0. for mask in (m,pos&~m,~pos)])
    weight=np.select([m,pos],strat[:2],default=strat[2])
    for loc in ("center","vh"):
        half=np.stack([d[k+"."+loc][idx,1] for k in (a,b)],1)
        both=half*pp
        diff=np.diff(both,axis=1).ravel()
        fields=dict(**base,R_half=pick(both),Rc_half=pick(half*sub),T_half=pick(half*(xy>0)),
                    query_half=both[:,0]+use.mean()*diff,strat_half=both[:,0]+weight*diff)
        row=tables[loc,name]
        for col,val in fields.items():
            assert abs(val.sum()-row[col])<1.e-9,(loc,name,col,val.sum(),row[col])
    cols=np.column_stack([fields[k] for k in ("R_half","R_micro","R_fp")])
    # Negative controls hold the actual cutoff roster fixed. Include strata outside tiny.
    both=np.stack((both,pp*m[:,None],pp*(~pos[:,None])),2)
    gain=both[:,1]-both[:,0]
    return cols,both[:,0]+use.mean()*gain,both[:,0]+weight[:,None]*gain


def replay(data,source,model,rep,p,fold,h,half,lookup):
    d,raw,x,y=data[p]
    ix=np.flatnonzero(half[p]==h)
    other=np.flatnonzero(half[p]!=h)
    j=load(model,f"{p}-{fold}.{rep}.{h}.npz")
    np.testing.assert_array_equal(j["ix"],ix)
    fit=[q for q in P if q!=p]
    check_ridge(np.concatenate([data[q][2][16:-56] for q in fit]),np.concatenate([data[q][3] for q in fit]),j["weights"][0])
    check_ridge(x[16+other],y[other],j["weights"][1])
    rows=np.r_[np.arange(16),ix+16,np.arange(len(x)-56,len(x))]
    z=np.c_[x[rows],np.ones(len(rows))]
    pred=np.column_stack([z@coef for coef in j["weights"]])
    oracle=np.column_stack([pred,raw[rows,0],raw[rows,2],-raw[rows,0],-pred[:,0]])
    np.testing.assert_allclose(oracle,j["scores"],rtol=0,atol=1.e-12)
    np.testing.assert_array_equal(j["online"],j["scores"]>np.sort(j["scores"][:16],axis=0)[-5])
    np.testing.assert_array_equal(j["high4"],raw[rows,0]>np.sort(raw[:16,0])[-4])
    for part,k in ((slice(16,-56),round(len(ix)/3)),(slice(-56,None),19)):
        v=j["scores"][part]
        a=j["quota"][part]
        assert np.all(a.sum(0)==k)
        assert (np.where(a,v,np.inf).min(0)>=np.where(~a,v,-np.inf).max(0)).all()
    pred={}
    for tag in ("quota","online"):
        for i,key in enumerate(NAMES):
            pred[tag+"."+key]=j[tag][16:,i]
    pred["online.high4"]=j["high4"][16:]
    pred["fixed.98"]=np.zeros(len(ix)+56,bool)
    pred["fixed.196"]=np.zeros(len(ix)+56,bool)
    pred["fixed.392"]=np.ones(len(ix)+56,bool)
    outcomes={k:scoring(d,rep,ix,v,k,lookup) for k,v in pred.items()}
    contrasts=[]
    for k,ref in COMPARE:
        cur=outcomes[k]
        base=cur[1] if ref=="query" else cur[2] if ref=="strat" else outcomes[ref][0]
        contrasts.append(cur[0]-base)
    return ix,np.stack(contrasts,axis=1),len(pred)*2


def repeatability(d,rep,halves,p):
    # One occurrence per held support and per image. Only retrospective within-tiny ranking.
    active=d[0]["tiny"]
    scores=[]
    result=[]
    for loc in ("center","vh"):
        for setting in ("T","R"):
            gain=[]
            for v in d:
                vals=[]
                for width in ("98","392"):
                    k=rep+width
                    s=v[k+".s"]
                    probab=(s[16:-56]>s[:16].max()).astype(float) if setting=="T" else prob(s[16:-56],s[-56:],2)
                    vals.append(probab*v[k+"."+loc][:,1])
                gain.append(vals[1]-vals[0])
            mat=np.stack(gain)
            for i,t in enumerate(mat):
                other=np.delete(mat,i,axis=0)
                est=other.mean(0)
                v=dict(product=p,rep=rep,loc=loc,setting=setting,fold=i,
                       gain=t.sum(),plus=t.clip(0).sum(),minus=(-t).clip(0).sum(),
                       true_pos=(t>1.e-9).sum(),true_neg=(t< -1.e-9).sum())
                for sign,tag in ((1,"up"),(-1,"down")):
                    target=t*sign>1.e-9
                    v[tag+"_agree"]=((other[:,target]*sign)>1.e-9).sum()/7
                    v[tag+"_flip"]=((other[:,target]*sign)<-1.e-9).sum()/7
                for key,z in (("other",est),("oracle",t),("random",np.zeros_like(t))):
                    value=0.
                    for h in (0,1):
                        sel=active&(halves==h)
                        k=round(sel.sum()/3)
                        if k:
                            a=z[sel];out=t[sel];cut=np.sort(a)[-k]
                            fraction=(k-(a>cut).sum())/(a==cut).sum()
                            value+=out[a>cut].sum()+fraction*out[a==cut].sum()
                    v[key]=value
                result.append(v)
    return result


def main():
    report,model,source=parents()[:3]
    assert read(report)["inputs"][:2]==[model,source] and read(model)["source"]==source
    records=pd.read_csv(parent_file(report,"half.csv")).to_dict("records")
    lookup={}
    for r in records:
        lookup.setdefault((r["rep"],r["fold"],r["product"],r["side"]),{})[r["loc"],r["plan"]]=r
    weight=[]
    ids=[];by={};halves={};tests={p:[] for p in P}
    generator=np.random.default_rng(5002)
    for p in P:
        rows=groups(p)[0][16:]
        members=read(source,p+".json")["ids"]
        assert [v["id"] for v in members]==[v["id"] for v in rows]
        split=np.array([v["half"] for v in members])
        order=sorted(range(len(rows)),key=lambda j:sha(("D50/5001/"+str(rows[j]["group"])).encode()))
        np.testing.assert_array_equal(split[order],np.arange(len(rows))%2)
        halves[p]=split
        ids.append(members)
        for h in (0,1):
            train=read(model,f"{p}.{h}.json")
            assert train["hold"]==[v["group"] for v in members if v["half"]==h]
            assert set(train["hold"]).isdisjoint(train["other"]+train["same"])
            assert set(train["same"])=={r["group"] for r in members if r["half"]!=h}
            assert set(train["other"]).isdisjoint(train["same"])
            assert len(train["other"])+len(members)==506
        boot=np.zeros((4096,len(rows)))
        for y in (0,1,2):
            ix=np.flatnonzero(np.array([int(v["label"])+int(v["tiny"]) for v in rows])==y)
            if len(ix):
                boot[:,ix]=generator.multinomial(len(ix),np.ones(len(ix))/len(ix),size=len(boot))
        weight.append(boot)
        by[p]=np.zeros((2,8,len(rows),len(COMPARE),3))
    assert len({v["group"] for seq in ids for v in seq})==506
    checked=0
    for fold in range(8):
        expired()
        for p in P:
            tests[p].append(load(source,f"{p}-{fold}.test.npz"))
        for i,rep in enumerate(REPS):
            data={}
            for p in P:
                fields=load(source,f"{p}-{fold}.visible.npz")
                raw=fields["raw"]
                z=((raw-raw[:16].mean(0))/np.maximum(raw[:16].std(0),1.e-8)).clip(-5.,5.)
                np.testing.assert_array_equal(np.c_[z,z*z],fields["x"])
                t=tests[p][fold]
                data[p]=(t,raw,fields["x"],labels(t,rep))
            for p in P:
                for h in (0,1):
                    ix,c,n=replay(data,source,model,rep,p,fold,h,halves,lookup[rep,fold,p,h])
                    by[p][i,fold,ix]=c
                    checked+=n
        print(fold,checked,flush=True)
    curves=np.concatenate([by[p] for p in P],axis=2)
    boot=np.concatenate(weight,axis=1)
    stats=[]
    for i,rep in enumerate(REPS):
        obs=curves[i].mean(0)
        spread=(boot@obs.reshape(len(obs),-1)).reshape(len(boot),len(COMPARE),3)
        lo,hi=np.percentile(spread,[2.5,97.5],axis=0)
        for j,(candidate,ref) in enumerate(COMPARE):
            row=dict(rep=rep,plan=candidate,ref=ref)
            for k,col in enumerate(("half","micro","fp")):
                val=curves[i,:,:,j,k].sum(1)
                pv=np.array([by[p][i,:,:,j,k].sum(1).mean() for p in P])
                row.update({col:val.mean(),col+"_lo":lo[j,k],col+"_hi":hi[j,k],
                        col+"_wins":int((val>1.e-9).sum()),col+"_other":val[1:].mean(),
                        col+"_products":(pv>1.e-9).sum(),col+"_worst5":val.mean()-pv.max()})
            stats.append(row)
    table("changes.csv",stats)
    repeated=pd.DataFrame([row for p in P for rep in REPS for row in repeatability(tests[p],rep,halves[p],p)])
    repeated.to_csv(OUT/"repeat_by.csv",index=False)
    repeated.drop(columns=["product"]).groupby(["rep","loc","setting","fold"]).sum().groupby(level=[0,1,2]).mean().to_csv(OUT/"repeat.csv")
    mix=pd.read_csv(parent_file(report,"mix.csv"))
    audit=[]
    for (rep,loc),g in mix.groupby(["rep","loc"]):
        chosen=g[g.chosen==1].sort_values("fold")
        for fold in range(8):
            part=g[g.fold==fold].set_index("plan")
            key=chosen.iloc[fold].plan
            r=dict(rep=rep,loc=loc,fold=fold,plan=key)
            for col in ("macro_R_half","macro_R_fp","R_half","R_fp","T_half","Rc_half"):
                a=part[col]
                r.update({col:a[key],col+"_random":a.mean(),col+"_max":a.max(),
                          col+"_change_bank":a.loc[chosen[chosen.fold!=fold].plan].mean()})
            audit.append(r)
    table("products.csv",audit)
    dump_metrics([metric("DINO50a","six-dev",r["rep"]+"."+r["plan"]+"-"+r["ref"],"R30_difference",r["half"],"items","changes.csv") for r in stats])
    save("summary.json",dict(inputs=parents(),models=384,replayed=checked,seed=5002,
       note="Two test halves, eight support groups, six development products. CIs conditional on fixed policies and ranks."))


if __name__=="__main__":
    main()
