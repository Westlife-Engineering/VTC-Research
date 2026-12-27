"""F01Lb. Independent object, fit, pair-order and assignment replays."""
from itertools import permutations
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from common import OUT,expired,parent_file,save
from contrast.score import P
from F01.lock import load
from scorecard import parents,read,table


def main():
    run,head,shape,score,lock=parents()[:5]
    rows=pd.read_csv(parent_file(score,"cases.csv")).set_index("id")
    weights=load(head,"coefficients.npz")
    meta=read(lock)
    codes=meta["questions"]["codes"]
    cells=pd.read_csv(parent_file(run,"cells.csv")).set_index(["product","code","arm"])
    cases={}
    for p in P:
        expired()
        z=load(lock,p+".npz")
        f=load(shape,p+".npz")
        selected=z["choice"][:,meta["methods"].index("b20")]
        i=np.flatnonzero(np.isin(z["ids"],rows.index))
        y=rows.loc[z["ids"][i]]
        assert (y["product"]==p).all()
        truth=np.array([codes.index(a) for a in y.object])
        train={}
        aligned=dict(morph=f["morph"],vision=f["visual"],D=z["delta"],single=z["single"],
                     wrong=z["wrong"],N=z["normal"],Q=z["query"])
        for name,x in aligned.items():
            a=x[:16].mean((0,1))
            b=np.sqrt(((x[:16]-a)**2).mean((0,1)))
            train[name]=((x[i,selected[i]]-a)/b.clip(min=1.e-8)).clip(-5,5)
        train["image"]=np.c_[train["morph"],train["vision"]]
        for k in ("D","single","wrong"):
            train["image_"+k]=np.c_[train["image"],train[k]]
        raw=np.stack([z["raw"][j,selected[j]].mean(0) for j in i])
        direct=raw-raw.mean(1,keepdims=True)
        cases[p]=(y.index.to_numpy(),np.eye(8)[truth],train,direct,i)
    ncheck=0;checked=0;drift=[]
    matrix=np.zeros((8,8))
    for p,(ids,t,x,direct,i) in cases.items():
        expired()
        bank=load(head,p+".npz")
        rest=[v for k,v in cases.items() if k!=p]
        assert sorted(weights[p+"_train"])==sorted(np.concatenate([v[0] for v in rest]))
        assert not set(ids)&set(weights[p+"_train"])
        y=np.concatenate([v[1]-v[1].mean(0) for v in rest])
        matrix+=(t-t.mean(0)).T@direct
        outputs={"D":direct}
        for name,u in x.items():
            a=np.concatenate([v[2][name]-v[2][name].mean(0) for v in rest])
            sys=np.concatenate([a,np.eye(a.shape[1])*np.sqrt(len(a)*.1)])
            sol=np.linalg.lstsq(sys,np.r_[y,np.zeros((a.shape[1],8))],rcond=None)[0]
            np.testing.assert_allclose(sol,weights[p+"_"+name],atol=1.e-9,rtol=0)
            pred=u@sol
            np.testing.assert_allclose(pred,bank[name][i],atol=1.e-9,rtol=0)
            outputs["fit_"+name]=pred
            ncheck+=1
        for name,val in outputs.items():
            for j,code in enumerate(codes[:8]):
                ix=t[:,j]>0
                if not ix.any():
                    continue
                m=ix.sum()
                w=rankdata(val[:,j])[ix].sum()-m*(m+1)/2
                known=cells.loc[(p,code,name)]
                expected=w/(m*(len(ix)-m))
                if abs(known.auc-expected)>1.e-10:
                    if name=="D":
                        z=load(lock,p+".npz")
                        old=z["delta"][i,z["choice"][i,meta["methods"].index("b20")]]
                        old=old-old.mean(-1,keepdims=True)
                    else:
                        old=bank[name[4:]][i]
                    w=rankdata(old[:,j])[ix].sum()-m*(m+1)/2
                    diff=np.max(np.abs(old[:,j]-val[:,j]))
                    assert abs(known.auc-w/(m*(len(ix)-m)))<1.e-10 and diff<1.e-9
                    drift.append(dict(product=p,code=code,arm=name,expected=expected,actual=known.auc,max_abs=diff))
                checked+=1
    count=0
    for v in permutations(range(8)):
        count+=int(np.trace(matrix[:,v])>=np.trace(matrix)-1.e-9)
    tab=pd.read_csv(parent_file(run,"permutation.csv"))
    entry=tab[(tab.task=="b20")&(tab.types=="all")&(tab.arm=="D")].iloc[0]
    assert entry.equal_or_better==count and abs(entry.score-np.trace(matrix)/275)<1.e-10
    save("summary.json",dict(inputs=parents(),weights=ncheck,cells=checked,drift=drift,equal_or_better=count))


if __name__=="__main__":
    main()
