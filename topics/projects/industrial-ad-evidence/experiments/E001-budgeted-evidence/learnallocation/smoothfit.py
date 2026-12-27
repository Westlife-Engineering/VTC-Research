"""DINO50b. Change only target definition. One input row per training item, one model per support."""
import numpy as np
from common import OUT,parent_file,expired,save,sha
from contrast.score import P
from learnallocation.prepare import REPS
from learnallocation.fit import ridge,lock,groups,feature
from learnallocation.smooth import NAMES
from scorecard import parents,read,table


def main():
    teacher,source,prior=parents()[:3]
    assert read(teacher)["source"]==read(prior)["source"]==source
    ident=groups(source)
    rows=[]
    for fold in range(8):
        expired()
        for p in P:
            x,raw=feature(source,p,fold)
            for h in (0,1):
                sel=np.array([i for i,r in enumerate(ident[p]) if r["half"]==h])
                held={ident[p][i]["group"] for i in sel}
                where=np.r_[np.arange(16),sel+16,np.arange(len(x)-56,len(x))]
                design=np.c_[x[where],np.ones(len(where))]
                tie=np.array([sha(("D50/tie/"+str(ident[p][i]["group"])).encode()) for i in sel])
                candidates=np.array([sha(("D50/n/"+str(i)).encode()) for i in range(56)])
                for rep in REPS:
                    stem=f"{p}-{fold}.{rep}.{h}"
                    weights=[]
                    for kind in ("other","same"):
                        seq=[(q,j) for q in P if p!=q for j in (0,1)] if kind=="other" else [(p,1-h)]
                        xs=[];ys=[];groups_used=[]
                        for q,j in seq:
                            with np.load(parent_file(teacher,f"{q}-{fold}.{rep}.train{j}.{kind}.npz")) as f:
                                y=f["y"]
                                indices=f["ix"]
                            assert y.shape[1]==(12 if kind=="other" else 8)
                            assert list(indices)==[i for i,r in enumerate(ident[q]) if r["half"]==j]
                            groups_used.extend(ident[q][i]["group"] for i in indices)
                            xs.append(feature(source,q,fold)[0][indices+16])
                            ys.append(y)
                        assert held.isdisjoint(groups_used) and groups_used==read(prior,f"{p}.{h}.json")[kind]
                        assert len(groups_used)==len(set(groups_used))
                        coef=ridge(np.concatenate(xs),np.concatenate(ys))
                        weights.append(coef)
                        rows.append(dict(product=p,fold=fold,half=h,rep=rep,kind=kind,train=len(groups_used),
                                       hold=len(held),one_norm=np.linalg.norm(coef[:-1,0]),
                                       seven_norm=np.linalg.norm(coef[:-1,coef.shape[1]//2])))
                    coeff=np.column_stack(weights)
                    score=design@coeff
                    quota=np.zeros_like(score,bool)
                    for j,m in enumerate(score.T):
                        quota[16:-56,j]=lock(m[16:-56],round(len(sel)/3),tie)
                        quota[-56:,j]=lock(m[-56:],19,candidates)
                    bound=np.sort(score[:16],axis=0)[-5]
                    active=score>bound
                    with np.load(parent_file(prior,stem+".npz")) as f:
                        np.testing.assert_array_equal(sel,f["ix"])
                        src=[0,1,12,13]
                        old=[0,1,5,6]
                        np.testing.assert_allclose(score[:,src],f["scores"][:,old],rtol=0,atol=1.e-11)
                        for k,a in (("quota",quota),("online",active)):
                            np.testing.assert_array_equal(a[:,src],f[k][:,old])
                        high4=f["high4"]
                    np.savez_compressed(OUT/(stem+".npz"),ix=sel,scores=score,weights=coeff,
                                        quota=quota,online=active,cuts=bound,high4=high4)
        print(fold,len(rows),flush=True)
    table("fit.csv",rows)
    save("summary.json",dict(inputs=parents(),teacher=teacher,source=source,names=NAMES,ridge=.1,
                checks=len(rows),replication="T signed, pure for same and other exactly reproduce all decisions."))
if __name__=="__main__":
    main()
