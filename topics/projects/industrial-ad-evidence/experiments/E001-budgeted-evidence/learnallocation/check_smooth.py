"""Verify each multi-support training target from uncorrected endpoints and audit paired changes."""
import pandas as pd
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from learnallocation.audit import check_ridge,scoring,load,prob
from learnallocation.smooth import NAMES,BASE,EXTRA
from learnallocation.prepare import REPS
from scorecard import parents,read,table,dump_metrics,metric


def expected(d,rep):
    output=[]
    for val in ("98","392"):
        a=rep+val
        score=d[a+".s"]
        x=score[16:-56]
        alert=x>score[:16].max()
        p=prob(x,score[-56:],2)
        cover=d[a+".center"][:,2]
        half=(cover>=.5).astype(float)
        output.append(np.column_stack([half*alert,half,cover,cover*alert,half*p,cover*p]))
    return output[1]-output[0]


def frame(job):
    return pd.read_csv(parent_file(job,"half.csv"))


def cases():
    for target in ("other","same"):
        for field in (BASE+EXTRA if target=="other" else BASE):
            for rule in ("quota","online"):
                key=rule+"."+target+".seven."+field
                for ref in (key.replace(".seven.",".one."),rule+".other.risk",rule+".other.tiny","fixed.196"):
                    yield key,ref


def main():
    repjob,model,teacher,source,base,prior=parents()[:6]
    assert read(repjob)["inputs"][:2]==[model,source] and read(model)["teacher"]==teacher
    df=frame(repjob)
    look={}
    for r in df.to_dict("records"):
        look.setdefault((r["rep"],r["fold"],r["product"],r["side"]),{})[r["loc"],r["plan"]]=r
    d={p:[load(source,f"{p}-{f}.test.npz") for f in range(8)] for p in P}
    meta={p:read(source,p+".json")["ids"] for p in P}
    groups={p:np.array([v["half"] for v in meta[p]]) for p in P}
    queries={p:[load(source,f"{p}-{f}.visible.npz")["x"] for f in range(8)] for p in P}
    boot=[]
    rng=np.random.default_rng(5002)
    for p in P:
        b=np.zeros((4096,len(meta[p])))
        pos=d[p][0]["pos"];tiny=d[p][0]["tiny"]
        for c in (~pos,pos&~tiny,tiny):
            n=int(c.sum())
            if n:
                b[:,c]=rng.multinomial(n,np.full(n,1/n),size=len(b))
        boot.append(b)
    boot=np.concatenate(boot,axis=1)
    changes=[];numeric=0
    checks=[*cases()]
    for rep in REPS:
        results=[]
        truth={p:np.stack([expected(a,rep) for a in d[p]]) for p in P}
        for f in range(8):
            expired()
            X={p:queries[p][f][16:-56] for p in P}
            yy={p:np.c_[truth[p][f],(truth[p].sum(0)-truth[p][f])/7] for p in P}
            scores=[]
            for p in P:
                others=[q for q in P if p!=q]
                product=np.zeros((len(meta[p]),len(checks),3))
                for h in (0,1):
                    z=f"{p}-{f}.{rep}.{h}.npz"
                    m=load(model,z); b=load(prior,z)
                    ix=np.flatnonzero(groups[p]==h)
                    np.testing.assert_array_equal(ix,m["ix"])
                    np.testing.assert_array_equal(ix,b["ix"])
                    check_ridge(np.vstack([X[q] for q in others]),np.vstack([yy[q] for q in others]),m["weights"][:,:12])
                    mask=groups[p]!=h
                    check_ridge(X[p][mask],yy[p][mask][:,[0,1,2,3,6,7,8,9]],m["weights"][:,12:])
                    j=np.r_[np.arange(16),ix+16,np.arange(len(X[p])+16,len(X[p])+72)]
                    raw=queries[p][f][j]
                    np.testing.assert_allclose(np.c_[raw,np.ones(len(raw))]@m["weights"],m["scores"],rtol=0,atol=1.e-11)
                    np.testing.assert_array_equal(m["online"],m["scores"]>np.sort(m["scores"][:16],axis=0)[-5])
                    for part,k in ((slice(16,-56),round(len(ix)/3)),(slice(-56,None),19)):
                        v=m["scores"][part];a=m["quota"][part]
                        assert (a.sum(0)==k).all()
                        assert (np.where(a,v,np.inf).min(0)>=np.where(~a,v,-np.inf).max(0)).all()
                    tables=look[rep,f,p,h]
                    values={}
                    for rule in ("quota","online"):
                        for l,key in enumerate(NAMES):
                            k=rule+"."+key
                            take=m[rule][16:,l]
                            values[k]=scoring(d[p][f],rep,ix,take,k,tables)[0]
                            numeric+=2
                        old={}
                        for l,key in enumerate(("other.risk","other.tiny")):
                            k=rule+"."+key
                            take=b[rule][16:,(2,4)[l]]
                            # Reference only uses actual route scores. Keep its own threshold assignments.
                            y=np.stack([d[p][f][rep+sz+".s"] for sz in ("98","392")],1)
                            a=(y[16:]-y[:16].max(0))/y[:16].std(0)
                            keep=take[:-56]
                            s=np.where(keep,a[ix,1],a[ix,0])
                            pp=prob(s,np.where(take[-56:],a[-56:,1],a[-56:,0]),2)
                            ok=np.where(keep,d[p][f][rep+"392.vh"][ix,1],d[p][f][rep+"98.vh"][ix,1])
                            values[k]=np.column_stack((pp*ok,pp*d[p][f]["tiny"][ix],pp*~d[p][f]["pos"][ix]))
                    values["fixed.196"]=scoring(d[p][f],rep,ix,np.zeros(len(ix)+56,bool),"fixed.196",tables)[0]
                    product[ix]=np.stack([values[a]-values[b] for a,b in checks],axis=1)
                scores.append(product)
            results.append(np.concatenate(scores))
            print(rep,f,numeric,flush=True)
        mat=np.stack(results)
        assert mat.shape==(8,506,len(checks),3)
        bootvals=(boot@mat.mean(0).reshape(506,-1)).reshape(len(boot),len(checks),3)
        lo,hi=np.percentile(bootvals,[2.5,97.5],axis=0)
        combined=pd.concat([df,frame(base)]).drop_duplicates(["fold","rep","loc","product","side","plan"])
        eligible=combined[(combined["loc"]=="vh")&(combined.rep==rep)]
        cmp=eligible.groupby(["plan","fold"])[["R_half","R_micro","R_fp"]].sum()
        for i,(candidate,reference) in enumerate(checks):
            a=dict(rep=rep,plan=candidate,ref=reference)
            y=mat[:,:,i].sum(1)
            np.testing.assert_allclose(y,(cmp.loc[candidate]-cmp.loc[reference]).to_numpy(),atol=1.e-9,rtol=0)
            for j,k in enumerate(("half","micro","fp")):
                a.update({k:y[:,j].mean(),k+"_other":y[1:,j].mean(),k+"_wins":(y[:,j]>1.e-9).sum(),
                          k+"_lo":lo[i,j],k+"_hi":hi[i,j]})
            changes.append(a)
    table("changes.csv",changes)
    dump_metrics([metric("DINO50b","six-dev",r["rep"]+"."+r["plan"]+"-"+r["ref"],"R30_diff",r["half"],"items","changes.csv") for r in changes])
    save("summary.json",dict(inputs=parents(),heads=NAMES,checked=numeric,comparisons=len(changes),boot_seed=5002))


if __name__=="__main__":
    main()
