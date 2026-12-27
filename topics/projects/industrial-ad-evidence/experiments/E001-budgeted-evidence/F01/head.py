"""F01Lb. Product-exclusive regression for comparing readout content on the known-visible subtask."""
import numpy as np
from common import OUT, expired, product_rows, save
from contrast.score import P
from F01.lock import load
from scorecard import parents,read,table
from pathlib import Path


def center(x):
    return x-x.mean(-1,keepdims=True)


def features(lock,shape,p,index):
    z=load(lock,p+".npz")
    f=load(shape,p+".npz")
    np.testing.assert_array_equal(z["ids"],f["ids"])
    base=dict(morph=f["morph"],vision=f["visual"],D=z["delta"],Q=z["query"],N=z["normal"],
              single=z["single"],wrong=z["wrong"])
    scaled={}
    for name,x in base.items():
        norm=x[:16].reshape(-1,8)
        scaled[name]=((x-norm.mean(0))/np.maximum(norm.std(0),1.e-8)).clip(-5,5)
    scaled["image"]=np.concatenate([scaled["morph"],scaled["vision"]],-1)
    for label in ("D","single","wrong"):
        scaled["image_"+label]=np.concatenate([scaled["image"],scaled[label]],-1)
    ix=np.arange(len(z["ids"]))
    y=z["choice"][:,index]
    return z["ids"],{k:x[ix,y] for k,x in scaled.items()}


def examples(p,ids,codes):
    dev=product_rows(p,"manifest" if p in P[:2] else "extension",roles=("dev",))["dev"]
    refs={k:j for j,k in enumerate(ids)}
    labels=[r for r in dev if r["label"]]
    indices=[refs[r["id"]] for r in labels]
    y=np.array([codes.index(Path(r["path"]).name.split("_NG_")[-1].split("_")[0]) for r in labels])
    assert y.max()<8 and len(set(indices))==len(indices)
    return indices,np.eye(8)[y]


def main():
    lock,shape=parents()[:2]
    meta=read(lock)
    codes=meta["questions"]["codes"]
    obs={p:features(lock,shape,p,meta["methods"].index("b20")) for p in P}
    trace=[]
    params={}
    for test in P:
        expired()
        ids,x=obs[test]
        train=[p for p in P if p!=test]
        labels={p:examples(p,obs[p][0],codes) for p in train}
        tag=np.concatenate([obs[p][0][labels[p][0]] for p in train])
        assert not set(tag)&set(ids)
        params[test+"_train"]=tag
        count=sum(y.sum(0) for i,y in labels.values())
        params[test+"_count"]=count
        y=np.concatenate([a-a.mean(0) for _,a in labels.values()])
        out={}
        for name,target in x.items():
            arr=[]
            for p,(selected,_) in labels.items():
                local=obs[p][1][name][selected]
                arr.append(local-local.mean(0))
            xx=np.concatenate(arr)
            w=np.linalg.solve(xx.T@xx+np.eye(xx.shape[1])*(.1*len(y)),xx.T@y)
            params[test+"_"+name]=w
            out[name]=target@w
            trace.append(dict(product=test,arm=name,dim=len(w),n=len(y),norm=np.linalg.norm(w)))
        np.savez_compressed(OUT/(test+".npz"),ids=ids,training=count,**out)
    np.savez_compressed(OUT/"coefficients.npz",**params)
    table("trace.csv",trace)
    save("summary.json",dict(inputs=parents(),arms=list(out),folds=6,ridge=.1,
               mode="Other five products' development positives only, per-product centred loss."))


if __name__=="__main__":
    main()
