"""Exact finite-population threshold effects. Pair methods on identical sampled workpieces."""
from math import comb
import numpy as np
import pandas as pd
from common import OUT,EXPAND,expired,parent_file,save
from contrast.score import P
from thresholdsource.prepare import ARMS,PAIRS,RULES
from validationcost.law import joint
from scorecard import parents,read,table

SOURCES=("train","test")
METRICS=("half","micro","fp","tp","coverage")


def choose(n,k):
    return np.array([comb(int(x),k) for x in n],float)


def rates(block,n,m,r):
    # Probability that fewer than r of 'block' competitors are in m sampled positions.
    return sum(choose(block,i)*choose(n-block,m-i) for i in range(r))/np.array([comb(int(z),m) for z in n])


def both(a,b,loo,m,r):
    one=(a&b).sum(1)-loo
    left=(a&~b).sum(1)
    right=(~a&b).sum(1)
    zero=(~a&~b).sum(1)
    ways=sum(choose(one,i)*choose(left,j)*choose(right,k)*choose(zero,m-i-j-k)
             for i in range(r) for j in range(r-i) for k in range(r-i))
    return ways/np.array([comb(int(z),m) for z in a.shape[1]-loo])


def pmf(a,b,q,r,donor1,donor2,m,k):
    # Positive queries only: all positives use one common draw of m normal objects.
    law=joint(donor1,donor2,m,k)
    x=(a[:,None]>np.sort(donor1)[::-1])&q[:,None]
    y=(b[:,None]>np.sort(donor2)[::-1])&r[:,None]
    delta=x.sum(0)[:,None]-y.sum(0)[None,:]
    return np.bincount((delta+len(a)).ravel(),weights=law.ravel(),minlength=len(a)*2+1)


def effects(table,normal,tiny,n):
    return dict(half=table[:,1],micro=tiny.astype(float),fp=normal.astype(float),tp=(~normal).astype(float),
                coverage=table[:,2])


def desc(y):
    v=np.arange(len(y))-len(y)//2
    expected=y@v
    a,b=np.searchsorted(y.cumsum(),[.025,.975])
    return dict(expect=expected,sd=(y@((v-expected)**2))**.5,
                win=y[v>0].sum(),tie=y[v==0].sum(),lose=y[v<0].sum(),lo=v[a],hi=v[b])


def main():
    job=parents()[0]
    assert read(job)["arms"]==list(ARMS)
    totals=[];paired=[];probs={};raw={};distribution=[]
    checks=0
    for p in P:
        expired()
        with np.load(parent_file(job,p+".npz")) as z:
            scores,areas,normal,tiny=[z[k] for k in ("scores","quality","normal","tiny")]
        n=len(normal)
        arrays={}
        for rule,(m,k) in RULES.items():
            if normal.sum()<=m:
                continue
            for src in SOURCES:
                loo=normal.astype(int) if src=="test" else np.zeros(n,int)
                arr=np.empty((8,len(ARMS),n))
                for f in range(8):
                    expired()
                    fresh={}
                    common=dict(product=p,rule=rule,source=src,fold=f,n=n,negative=normal.sum(),tiny=tiny.sum())
                    for j,name in enumerate(ARMS):
                        s=scores[f,j]
                        dev=s[:n]
                        pool=dev[normal] if src=="test" else s[-56:]
                        blocker=pool[None,:]>=dev[:,None]
                        cnt=blocker.sum(1)-loo
                        assert (cnt>=0).all() and len(pool)>=m+loo.max()
                        a=rates(cnt,len(pool)-loo,m,k)
                        arr[f,j]=a
                        target=effects(areas[f,j],normal,tiny,n)
                        fresh[name]=(dev,pool,blocker,a,target)
                        if src=="test":
                            assert len(np.unique(pool))==len(pool)
                            assert abs(a[normal].sum()-normal.sum()*k/(m+1))<1.e-9
                        row=dict(**common,arm=name,**{col:a@v for col,v in target.items()},
                                 ratio=a@target["half"]/tiny.sum(),fpr=a[normal].mean())
                        totals.append(row)
                    for name,ref in PAIRS:
                        dev,pool,x,aa,u=fresh[name]
                        other,otherpool,y,ab,v=fresh[ref]
                        shared=both(x,y,loo,m,k)
                        assert np.max(shared-np.minimum(aa,ab))<1.e-12 and np.min(shared-aa-ab+1)>-1.e-12
                        row=dict(**common,arm=name,ref=ref)
                        for col in METRICS[:-1]:
                            overlap=shared*(u[col]*v[col])
                            up=(aa*u[col]-overlap).sum()
                            down=(ab*v[col]-overlap).sum()
                            row.update({col:up-down,col+"_up":up,col+"_down":down})
                        a=u["half"].astype(bool);b=v["half"].astype(bool)
                        row.update(common=((aa-ab)[a&b]).sum(),left=aa[a&~b].sum(),right=ab[b&~a].sum(),
                                   ratio=row["half"]/tiny.sum(),fp_swap=(aa+ab-2*shared)[normal].sum())
                        assert abs(row["common"]+row["left"]-row["right"]-row["half"])<1.e-9
                        paired.append(row)
                        out=pmf(dev[tiny],other[tiny],a[tiny],b[tiny],pool,otherpool,m,k)
                        check=desc(out)
                        assert abs(check["expect"]-row["half"])<1.e-8
                        probs[rule,src,f,p,name,ref]=out
                        checks+=1
                arrays[rule+"."+src]=arr
        np.savez_compressed(OUT/(p+".npz"),**arrays)
    for rule,(m,k) in RULES.items():
        scope=P if rule=="M14" else EXPAND
        for name,ref in PAIRS:
            runs={s:[] for s in (*SOURCES,"test-train")}
            for f in range(8):
                expired()
                for src in SOURCES:
                    law=np.ones(1)
                    for p in scope:
                        law=np.convolve(law,probs[rule,src,f,p,name,ref])
                    runs[src].append(law)
                runs["test-train"].append(np.convolve(runs["test"][-1],runs["train"][-1][::-1]))
            for src,group in runs.items():
                avg=np.mean(group,axis=0)
                assert abs(avg.sum()-1)<1.e-10
                raw[".".join((rule,src,name,ref))]=np.stack(group)
                distribution.append(dict(rule=rule,source=src,arm=name,ref=ref,**desc(avg)))
    np.savez_compressed(OUT/"distributions.npz",**raw)
    table("distribution.csv",distribution)
    for label,records,keys in (("routes",totals,["rule","source","arm"]),("pairs",paired,["rule","source","arm","ref"])):
        frame=pd.DataFrame(records)
        frame.to_csv(OUT/(label+"-full.csv"),index=False)
        by=frame.drop(columns="fold").groupby(keys+["product"]).mean().reset_index()
        by.to_csv(OUT/(label+"-by.csv"),index=False)
        avg=by.drop(columns="product").groupby(keys).sum()
        avg["ratio"]/=by.groupby(keys).size()
        if "fpr" in avg:
            avg["fpr"]/=by.groupby(keys).size()
        avg.reset_index().to_csv(OUT/(label+".csv"),index=False)
    save("summary.json",dict(inputs=parents(),checks=checks,routes=len(totals),pairs=len(paired),scope="R30,R30c P1 only; M14 all six"))


if __name__=="__main__":
    main()
