"""C02: decomposition of a risk-based 72→192 decision into fit offset and residual.

Only the fit mean, fixed reference and pre-decision signal are available online.
Counterfactual shuffles and paired score shifts are offline diagnostics.
"""
import json
import numpy as np
from scipy.stats import rankdata
from common import OUT, metrics, save
from layout.score import read_runs


def permutation(a, b, gate, n, y, m, rng):
    # Shuffle fit and dev separately. Includes the threshold response to shuffled fit allocations.
    h = np.concatenate([rng.permuted(np.broadcast_to(g,(2048, len(g))),axis=1)
                        for g in [gate[:n],gate[n:]]], axis=1)
    assert (h[:,n:].sum(1)==gate[n:].sum()).all() and (h[:,:n].sum(1)==gate[:n].sum()).all()
    v=np.where(h,b,a)
    decision=v[:,n:]>v[:,:n].max(1,keepdims=True)
    rank=rankdata(v[:,n:],axis=1)
    auc=(rank[:,y].sum(1)-y.sum()*(y.sum()+1)/2)/(y.sum()*(~y).sum())
    return {name:[float(x.mean()), *np.quantile(x,[.025,.975]).tolist()] for name,x in
            [("auc",auc), ("micro",decision[:,m].sum(1)), ("tp",decision[:,y].sum(1)), ("fp",decision[:,~y].sum(1))]}


def decompose(items, ctrl, q, donor, n):
    assert n==16
    source=ctrl["arms"]["source"]
    y=np.array([v["label"] for v in q[n:]],dtype=bool)
    m=np.array([v["tiny"] for v in q[n:]],dtype=bool)
    risk=np.array([v["direct"][source+"72"]["peak"] for v in items])
    gate=risk>np.sort(risk[:n])[11]
    result={}
    for key in ("uniform","mean","top"):
        small,large=[np.array([v["results"][key+k]["score"] for v in items]) for k in ("72","192")]
        template=ctrl["fixed"]["192"]["score"]-ctrl["fixed"]["72"]["score"]
        delta=large-small
        center=delta[:n].mean()
        raw=np.where(gate,large,small)
        fitted=raw - gate * center
        norm=lambda x:(x-x[:n].mean())/max(x[:n].std(),1e-6)
        options=dict(low=small, high=large, raw=raw, shifted_only=small+gate*center,
                     fixed_reference=raw-gate*template, centered=fitted,
                     standardized=np.where(gate,norm(large),norm(small)),
                     reverse_raw=np.where(~gate,large,small), reverse_shifted=small+(~gate)*center,
                     reverse_centered=np.where(~gate,large-center,small))
        score,alarms={},{}
        for name,v in options.items():
            score[name],alarms[name]=metrics(v[n:],y,m,v[:n],alarms.get("low"))
            score[name]["fixed_threshold"]=dict(micro=int(((v[n:]>small[:n].max())&m).sum()),
                                                fp=int(((v[n:]>small[:n].max())&~y).sum()))
        for name,a,b in [("raw",small,large),("centered",small,large-center),
                         ("standardized",norm(small),norm(large)),("shifted_only",small,small+center)]:
            score[name]["permutation"]=permutation(a,b,gate,n,y,m,np.random.default_rng(42))
        result[key]=dict(fit_delta=float(center), sd_delta=float(delta[:n].std()), template=template,
                         high=int(gate[n:].sum()), pos_avg=float(delta[n:][y].mean()),
                         neg_avg=float(delta[n:][~y].mean()), metrics=score)
        print(ctrl["arms"]["product"],source,key,"center",round(center,3),
              " ".join(f"{name}:{v['auc']:.3f}/{v['micro']}/{v['fp']}" for name,v in score.items()))
    return result


if __name__=="__main__":
    summary = {p:{src:decompose(*vals) for src,vals in arms.items()} for p,arms in read_runs().items()}
    save("summary.json", summary)
