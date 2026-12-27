"""D70a. Delete one physical normal across supports and separate product and query variation."""
import numpy as np
import pandas as pd
from common import OUT,expired,EXPAND,parent_file,save
from contrast.score import P
from scorecard import parents,read,table
from thresholdsource.prepare import ARMS,RULES,PAIRS
from thresholdsource.source import SOURCES
from validationcost.law import ranklaw


def drop(pool,dev,truth,m,r):
    # Under deletion of rank k, the remaining sorted list is the concatenation
    # of the original ranks on each side. Directly evaluate the two weighted sums.
    order=np.argsort(-pool,kind="stable")
    ranked=pool[order]
    hits=(dev[:,None]>ranked)
    prob=hits@ranklaw(pool,m,r)[1]
    w=ranklaw(pool[1:],m,r)[1]
    tally=truth.T@hits
    left=np.cumsum(tally[:,:-1]*w,axis=1)
    right=np.cumsum((tally[:,1:]*w)[:,::-1],axis=1)[:,::-1]
    vals=np.pad(left,((0,0),(1,0)))+np.pad(right,((0,0),(0,1)))
    np.testing.assert_allclose(vals.mean(1),truth.T@prob,rtol=0,atol=1.e-9)
    inv=order.argsort()
    return prob,vals[:,inv].T-prob@truth,inv+1


def blocks(p,src,scope):
    return np.array([p==q for q in scope])


def main():
    result,base=parents()[:2]
    names=list(ARMS)
    raw=pd.read_csv(parent_file(result,"pairs-full.csv")).set_index(["product","rule","source","fold","arm","ref"])
    records=[];sketch=[];stats=[];choices=[];boots=[];aligned={}
    for p in P:
        expired()
        meta=read(base,p+".json")
        with np.load(parent_file(base,p+".npz")) as f,np.load(parent_file(result,p+".npz")) as prior:
            s,areas,normal,tiny=[f[k] for k in ("scores","quality","normal","tiny")]
            n=len(tiny)
            for rule,(m,r) in RULES.items():
                if m>=normal.sum():
                    continue
                for src in SOURCES:
                    ids=np.asarray(meta["dev"])[normal] if src=="test" else np.asarray(meta["members"])
                    roster=np.zeros((8,len(ARMS),len(ids),2))
                    ranks=np.zeros((8,len(ARMS),len(ids)),int)
                    probs=prior[rule+"."+src]
                    for f in range(8):
                        expired()
                        inpool=np.arange(len(ids)) if src=="test" else np.flatnonzero(np.arange(64)//8!=f)
                        for j,arm in enumerate(ARMS):
                            dev=s[f,j,:n]
                            pool=dev[normal] if src=="test" else s[f,j,-56:]
                            truth=np.stack([areas[f,j,:,1],tiny],1)
                            a,change,k=drop(pool,dev,truth,m,r)
                            roster[f,j,inpool]=change
                            ranks[f,j,inpool]=k
                            np.testing.assert_allclose(a[~normal],probs[f,j,~normal],atol=1.e-12,rtol=0)
                            if src=="test":
                                for i,index in enumerate(np.flatnonzero(normal)):
                                    cut,w=ranklaw(np.delete(pool,i),m,r)
                                    assert abs((dev[index]>cut)@w-probs[f,j,index])<1.e-12
                            else:
                                np.testing.assert_allclose(a,probs[f,j],atol=1.e-12,rtol=0)
                    for arm,ref in PAIRS:
                        j,k=names.index(arm),names.index(ref)
                        group=dict(product=p,rule=rule,source=src,arm=arm,ref=ref)
                        a=probs[:,j];b=probs[:,k]
                        x=a*areas[:,j,:,1]-b*areas[:,k,:,1]
                        y=(a-b)*tiny[None]
                        z=(a-b)*normal[None]
                        aligned[p,rule,src,arm,ref]=np.stack([x,y,z],axis=-1)
                        for f in range(8):
                            v=raw.loc[p,rule,src,f,arm,ref]
                            assert abs(x[f].sum()-v["half"])<1.e-9
                        l=roster[:,j];h=roster[:,k]
                        d=l-h
                        p1=ranks[:,j];p2=ranks[:,k]
                        assert np.array_equal(p1>0,p2>0)
                        for i,id in enumerate(ids):
                            active=p1[:,i]>0
                            stats.append(dict(**group,id=id,active=active.sum(),
                                   first_a=(p1[:,i]==1).sum(),first_b=(p2[:,i]==1).sum(),
                                   rank_a=p1[active,i].mean(),rank_b=p2[active,i].mean(),
                                   delta=d[:,i,0].mean(),micro=d[:,i,1].mean(),
                                   delta_a=l[:,i,0].mean(),delta_b=h[:,i,0].mean()))
                        for side,rank in (("arm",p1),("ref",p2)):
                            top=(rank==1).argmax(1)
                            idx=np.arange(8)
                            choices.append(dict(**group,at=side,distinct=len(set(top)),shared=((p1==p2)&(p1==1)).sum(),
                                      delta=d[idx,top,0].mean(),micro=d[idx,top,1].mean()))
            aligned[p,"flags"]=(normal,tiny)
    allstats=pd.DataFrame(stats)
    allstats.to_csv(OUT/"influence-full.csv",index=False)
    pd.DataFrame(choices).to_csv(OUT/"maxima.csv",index=False)
    for rule,scope in (("R30",EXPAND),("R30c",EXPAND),("M14",P),("M14",EXPAND)):
        rng=np.random.default_rng(7001)
        total=sum(len(aligned[p,"flags"][0]) for p in scope)
        weight=np.zeros((4096,total))
        offset=0
        for p in scope:
            neg,tiny=aligned[p,"flags"]
            for test in (neg,tiny,~(neg|tiny)):
                ids=np.flatnonzero(test)+offset
                if len(ids):
                    weight[:,ids]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=len(weight))
            offset+=len(neg)
        for arm,ref in PAIRS:
            data={src:[aligned[p,rule,src,arm,ref] for p in scope] for src in SOURCES}
            data["test-train"]=[a-b for a,b in zip(data["test"],data["train"])]
            for src,x in data.items():
                group=dict(scope=len(scope),rule=rule,source=src,arm=arm,ref=ref)
                stack=np.concatenate(x,axis=1)
                row=group.copy()
                for k,name in enumerate(("half","micro","fp")):
                    per=stack[:,:,k].mean(0)
                    row[name]=per.sum()
                    row[name+"_lo"],row[name+"_hi"]=np.quantile(weight@per,[.025,.975])
                product=np.array([v[:,:,0].sum(1).mean() for v in x])
                scores=stack[:,:,0].sum(1)
                row.update(positive_folds=(scores>0).sum(),fold_min=scores.min(),fold_max=scores.max(),
                           positive_products=(product>0).sum(),drop_min=row["half"]-product.max(),
                           drop_max=row["half"]-product.min(),largest=scope[product.argmax()])
                boots.append(row)
                for p,d in zip(scope,product):
                    records.append(dict(**group,removed=p,contribution=d,remaining=row["half"]-d))
                if src=="test-train":
                    continue
                v=allstats[(allstats.rule==rule)&(allstats.source==src)&(allstats.arm==arm)&
                           (allstats.ref==ref)&allstats["product"].isin(scope)]
                assert abs(v.delta.sum())<1.e-8
                worst=v.iloc[np.argmax(abs(v.delta.to_numpy()))]
                post=row["half"]+v.delta.to_numpy()
                sketch.append(dict(**group,base=row["half"],minimum=post.min(),maximum=post.max(),
                    flips=np.sum(post*row["half"]<0),num=len(post),product=worst["product"],id=worst.id,
                    maxdelta=worst.delta,active=worst.active,top_arm=worst.first_a,top_ref=worst.first_b,
                    arm_change=worst.delta_a,ref_change=worst.delta_b))
    table("sensitivity.csv",boots)
    table("delete-product.csv",records)
    table("influence.csv",sketch)
    save("summary.json",dict(inputs=parents(),records=len(stats),rows=len(boots),repeats=4096,seed=7001))


if __name__=="__main__":
    main()
