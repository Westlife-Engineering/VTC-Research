"""F01Lb. Exhaustive vocabulary assignment and within-product generalisation of type readouts."""
from functools import lru_cache
from itertools import permutations
import numpy as np
import pandas as pd
from common import OUT, expired, parent_file, save
from contrast.score import P
from F01.lock import load
from F01.head import center
from scorecard import parents,read,table,dump_metrics,metric


@lru_cache(maxsize=None)
def maps(subset):
    return np.array(list(permutations(subset)))


def collect(lock,score,head):
    labels=pd.read_csv(parent_file(score,"cases.csv")).set_index("id")
    codes=read(lock)["questions"]["codes"][:8]
    b20=read(lock)["methods"].index("b20")
    methods=read(head)["arms"]
    actual=[]; blind=[]; truth=[]; counts={}
    for p in P:
        z=load(lock,p+".npz")
        h=load(head,p+".npz")
        np.testing.assert_array_equal(z["ids"],h["ids"])
        counts[p]=h["training"]
        for i,uid in enumerate(z["ids"]):
            if uid not in labels.index:
                continue
            r=labels.loc[uid]
            assert r["product"]==p
            j=z["choice"][i,b20]
            assert j==r["b20"]
            y=codes.index(r["code"])
            hit=np.array([r["first"],r["second"]])
            x=dict(D=z["delta"][i],Q=z["query"][i],N=z["normal"][i],
                   single=z["single"][i],wrong=z["wrong"][i])
            x.update({"code"+str(k):z["raw"][i,:,k,:] for k in range(9)})
            data={k:center(v) for k,v in x.items()}
            actual.append(dict(product=p,y=y,tiny=r["tiny"],alarm=r["alert"],hard=int(hit.sum()==1),
                               location=int(hit[j]),id=uid))
            scores={k:v[j] for k,v in data.items()}
            for k in ("D","single"):
                scores[k+"_contrast"]=data[k][j]-data[k][1-j]
            scores.update({"fit_"+k:h[k][i] for k in methods})
            blind.append(scores)
            a=hit.argmax()
            truth.append({k:v[a]-v[1-a] for k,v in data.items()})
    assert len(actual)==len(labels)==275
    def stack(items):
        return {k:np.stack([r[k] for r in items]) for k in items[0]}
    return pd.DataFrame(actual),stack(blind),stack(truth),counts,codes


def assign(frame,z,codes,task):
    result=[];matrix=[]
    y=frame.y.to_numpy()
    for sub,ix in (("all",list(range(8))),("exceptAK",[i for i in range(8) if i!=0]),
                   ("exceptHS",[i for i in range(8) if i!=3]),("exceptBoth",[1,2,4,5,6,7]),("both",[0,3])):
        use=np.isin(y,ix)
        lab=np.eye(8)[y[use]]
        names=frame["product"].to_numpy()[use]
        valid=0
        for p in np.unique(names):
            m=names==p
            valid+=int(m.sum())*(np.unique(lab[m].argmax(1)).size>1)
            lab[m]-=lab[m].mean(0)
        perm=maps(tuple(ix))
        for name,x in z.items():
            if name.startswith("fit_") or (name.startswith("code") and sub not in ("all","exceptBoth")):
                continue
            observed=x[use]
            mat=lab.T@observed/use.sum()
            score=mat[np.asarray(ix)[None,:],perm].sum(-1)
            full=np.trace(mat)
            assert abs(full-score[0])<1.e-9
            count=np.count_nonzero(score>=full-1.e-10)
            h=np.isin(y,ix)
            result.append(dict(task=task,types=sub,arm=name,n=int(h.sum()),eligible=valid,
                score=full,rank1=np.count_nonzero(observed.argmax(1)==y[h]),
                equal_or_better=count,total=len(perm),fraction=count/len(perm),best=score.max(),
                best_map=" ".join(codes[i] for i in perm[score.argmax()]),null=score.mean()))
            if sub=="all" and name in ("D","single","wrong","Q","N"):
                for i,key in enumerate(codes):
                    n=int((y==i).sum())
                    if not n:
                        continue
                    fields=mat[i]*len(y)/n
                    v=np.where(np.arange(8)==i,-np.inf,fields).argmax()
                    matrix.append(dict(task=task,arm=name,code=key,n=n,diag=fields[i],
                                   competitor=codes[v],off=fields[v],**dict(zip(codes,fields))))
    return result,matrix


def aucs(frame,z,counts,codes):
    records=[]
    y=frame.y.to_numpy()
    for p in P:
        rows=frame["product"].to_numpy()==p
        for i,k in enumerate(codes):
            a,b=rows&(y==i),rows&(y!=i)
            if not a.any() or not b.any():
                continue
            for name,x in z.items():
                score=x[:,i]
                diff=score[a,None]-score[b][None,:]
                auc=np.mean((diff>0)+.5*(diff==0))
                records.append(dict(product=p,code=k,arm=name,positive=a.sum(),others=b.sum(),train=counts[p][i],
                                   pairs=diff.size,auc=auc))
    d=pd.DataFrame(records)
    entries=[]
    for group in ("eligible","other","both","all",*codes):
        for name,t in d.groupby("arm"):
            if group!="all":
                t=t[t.train>0]
            if group=="both":
                t=t[t.code.isin(["AK","HS"])]
            elif group=="other":
                t=t[~t.code.isin(["AK","HS"])]
            elif group in codes:
                t=t[t.code==group]
            if not len(t):
                continue
            entries.append(dict(scope=group,arm=name,cells=len(t),products=t["product"].nunique(),
                        n=int(t.positive.sum()),pairs=t.pairs.sum(),average=t.auc.mean(),
                        weighted=np.average(t.auc,weights=t.pairs),above=(t.auc>.5).sum()))
    return entries,records


def main():
    lock,score,head,audit=parents()[:4]
    frame,blind,truth,counts,codes=collect(lock,score,head)
    pairs,raw=aucs(frame,blind,counts,codes)
    perm=[];mat=[]
    for name,sel,src in (("b20",np.ones(len(frame),bool),blind),("tiny",frame.tiny>0,blind),
                  ("alert",frame.alarm>0,blind),("known",frame.hard>0,truth),("miss",frame.location==0,blind)):
        expired()
        groups,entries=assign(frame[sel],{k:v[sel] for k,v in src.items()},codes,name)
        perm+=groups;mat+=entries
    known=next(v for v in perm if v["task"]=="known" and v["types"]=="all" and v["arm"]=="D")
    old=pd.read_csv(parent_file(audit,"deletion.csv"))
    key=old[(old.answer=="all")&(old.exclude=="none")].iloc[0]
    assert abs(known["score"]-key["diff"])<1.e-10
    assert known["rank1"]==52
    table("permutation.csv",perm)
    table("contrast.csv",mat)
    table("auc.csv",pairs)
    table("cells.csv",raw)
    dump_metrics([metric("F01Lb","six-dev",v["arm"],"within_product_auc",v["average"],"fraction","auc.csv")
                    for v in pairs if v["scope"]=="eligible"])
    save("summary.json",dict(inputs=parents(),n=len(frame),matched=len(pairs),tasks=len(perm),types=codes))


if __name__=="__main__":
    main()
