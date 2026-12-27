"""D50a. Before any test outcome is opened, lock the fits, predictions, and assignments."""
import numpy as np
from common import OUT,expired,parent_file,save,sha
from contrast.score import P
from learnallocation.prepare import REPS,LABELS
from scorecard import parents,read,table

MODEL=tuple(split+"."+t for split in ("other","same") for t in LABELS)
NAMES=MODEL+("maximum","gap","reverse","invert")
SETTINGS=("quota","online")


def ridge(x,y):
    # Intercept has no penalty. Lambda is applied to the sample-mean loss.
    a=x-x.mean(0)
    b=y-y.mean(0)
    w=np.linalg.solve(a.T@a+(.1*len(a))*np.eye(x.shape[1]),a.T@b)
    return np.vstack((w,y.mean(0)-x.mean(0)@w))


def groups(source):
    return {p:read(source,p+".json")["ids"] for p in P}


def feature(source,p,fold):
    with np.load(parent_file(source,f"{p}-{fold}.visible.npz")) as f:
        return f["x"],f["raw"]


def train(source,p,fold,rep,half,ident):
    with np.load(parent_file(source,f"{p}-{fold}.{rep}.train{half}.npz")) as f:
        ix=f["ix"]
        y=f["y"]
    assert list(ix)==[j for j,d in enumerate(ident[p]) if d["half"]==half]
    return ix,y


def lock(m,k,identity):
    # Development ranking within the held-out half only. Independent order for the 56.
    order=np.lexsort((identity,-m))
    a=np.zeros(len(m),bool)
    a[order[:k]]=True
    return a


def main():
    source=parents()[0]
    ident=groups(source)
    assert len({v["group"] for p in P for v in ident[p]})==506
    keys=read(source)["fields"]
    trace=[]
    for fold in range(8):
        expired()
        for p in P:
            test,raw=feature(source,p,fold)
            assert len(test)==16+len(ident[p])+56
            for half in (0,1):
                ix=np.array([i for i,r in enumerate(ident[p]) if r["half"]==half])
                hold={ident[p][i]["group"] for i in ix}
                rows=np.r_[np.arange(16),ix+16,np.arange(len(test)-56,len(test))]
                tie=np.array([sha(("D50/tie/"+str(ident[p][i]["group"])).encode()) for i in ix])
                key56=np.array([sha(("D50/n/"+str(i)).encode()) for i in range(56)])
                view=np.c_[test[rows],np.ones(len(rows))]
                for rep in REPS:
                    stem=f"{p}-{fold}.{rep}.{half}"
                    weights=[];groupmap=[]
                    for split in ("other","same"):
                        train_groups=[]
                        xs=[];ys=[]
                        if split=="other":
                            data=[(q,h) for q in P if q!=p for h in (0,1)]
                        else:
                            data=[(p,1-half)]
                        for q,h in data:
                            j,y=train(source,q,fold,rep,h,ident)
                            x=feature(source,q,fold)[0][j+16]
                            xs.append(x)
                            ys.append(y)
                            train_groups.extend(ident[q][i]["group"] for i in j)
                        assert len(set(train_groups))==len(train_groups) and hold.isdisjoint(train_groups)
                        if split=="other":
                            assert len(train_groups)+len(ident[p])==506
                        else:
                            assert len(train_groups)+len(ix)==len(ident[p])
                        y=np.concatenate(ys)
                        coef=ridge(np.concatenate(xs),y)
                        weights.append(coef)
                        groupmap.append(train_groups)
                        trace.append(dict(product=p,fold=fold,rep=rep,half=half,split=split,n=len(train_groups),
                            eval_n=len(ix),up=(y[:,0]>0).sum(),down=(y[:,0]<0).sum(),norm=np.linalg.norm(coef[:-1,0])))
                    linear=view@np.concatenate(weights,1)
                    maximum=raw[rows,keys.index("max")]
                    gap=raw[rows,keys.index("gap")]
                    scores=np.c_[linear,maximum,gap,-maximum,-linear[:,0]]
                    assert scores.shape==(len(rows),len(NAMES)) and np.isfinite(scores).all()
                    quota=np.zeros(scores.shape,bool)
                    cuts=np.sort(scores[:16],axis=0)[-5]
                    online=scores>cuts
                    for j,m in enumerate(scores.T):
                        quota[16:-56,j]=lock(m[16:-56],round(len(ix)/3),tie)
                        quota[-56:,j]=lock(m[-56:],19,key56)
                    # Extra D43 maxHigh.4 as a separate reference, not a learned score.
                    high4=maximum>np.sort(maximum[:16])[-4]
                    np.savez_compressed(OUT/(stem+".npz"),ix=ix,weights=np.stack(weights),scores=scores,
                                        quota=quota,online=online,cuts=cuts,high4=high4)
                    if fold==0 and rep==REPS[0]:
                        save(f"{p}.{half}.json",dict(hold=[ident[p][i]["group"] for i in ix],
                                                    other=groupmap[0],same=groupmap[1]))
        print(fold,len(trace),flush=True)
    table("fit.csv",trace)
    save("summary.json",dict(inputs=parents(),source=source,fields=keys,labels=LABELS,names=NAMES,
          rule="No routed test outcomes opened. Per-fold per-side fit. Each model reads one support variant per item.",
          batches=len(trace),ridge=.1,powers=[1,2],indices="visible T16, held-out half, 56 normal candidates"))


if __name__=="__main__":
    main()
