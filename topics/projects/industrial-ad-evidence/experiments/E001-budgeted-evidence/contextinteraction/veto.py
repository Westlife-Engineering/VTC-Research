"""PD04. Screen only two credible fixed-width arms using maximum drift."""
import numpy as np
from common import save
from contextinteraction.action import load,ACTIONS
from multitask.grade import bootstrap
from scorecard import read,parents,table,metric,dump_metrics


def veto(source,target,m):
    keys = sorted(source)
    assert source.keys()==target.keys() and all(source[k][0]==target[k][0] for k in keys)
    labels = [source[k][0][2:4] for k in keys]
    x = np.stack([source[k][1] for k in keys])
    y = np.stack([target[k][2][1:] for k in keys])
    domain = {k[0]:s[0] for k,s in zip(keys,labels)}
    imgs,ix = np.unique([k[0] for k in keys],return_inverse=True)
    boot = bootstrap([domain[i] for i in imgs])
    top = x==x.max(axis=1,keepdims=True)
    w = top/top.sum(axis=1,keepdims=True)
    baseline = np.zeros_like(w)
    for s in set(labels):
        ids = np.array([t==s for t in labels])
        baseline[ids]=w[ids].mean(axis=0)
    assert np.allclose(w.sum(0),baseline.sum(0))
    choices,detail = [],[]
    for j,a in enumerate(ACTIONS):
        detail.append(dict(teacher=m,arm=a,n=w[:,j].sum(),hit=w[:,j]@y[:,j],
                           excess=(w[:,j]-baseline[:,j])@y[:,j]))
        if j>=2:
            continue
        d = y[:,1-j]-y[:,j]
        v = np.bincount(ix.reshape(-1),(w[:,j]-baseline[:,j])*d)
        lo,hi = np.percentile(v[boot].sum(1),[2.5,97.5])
        choices.append(dict(teacher=m,base=a,n=len(keys),switch=w[:,j].sum(),
                            gain=w[:,j]@(d==1),loss=w[:,j]@(d==-1),original=y[:,j].sum(),
                            hit=y[:,j].sum()+w[:,j]@d,excess=v.sum(),lo=lo,hi=hi))
    return choices,detail


if __name__=="__main__":
    ids = parents()
    assert read(ids[4])["inputs"][:4]==ids[:4]
    data = dict(load(k) for k in ids[2:4])
    a,b = veto(data["3B"],data["7B"],"3B")
    c,d = veto(data["7B"],data["3B"],"7B")
    table("veto.csv",a+c)
    table("tails.csv",b+d)
    dump_metrics([metric("PD04 veto","mmad",r["teacher"]+"."+r["base"],"hit",r["hit"],
                         "expected count","veto.csv") for r in a+c])
    save("summary.json",dict(inputs=ids,n=144,questions=712,seed=2481,bootstrap=4096))
