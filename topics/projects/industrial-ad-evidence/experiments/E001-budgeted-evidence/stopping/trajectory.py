"""U03. Can b12 forecast b16->b23 final-score deviations on unseen queries?"""
from itertools import combinations
import numpy as np
from common import save, expired, sha
from scorecard import metric, parents, read, table, dump_metrics
from stopping.bounds import FIT, load, samples, training, stats, sumby


def linear(a,b,t,cut):
    # a, b are training and dev feature arrays of shape (scenario, rows, features).
    mu = a.mean(1,keepdims=True)
    ac = a-mu
    inv = np.linalg.inv(ac.transpose(0,2,1)@ac)
    assert np.linalg.cond(inv).max() < 1.e8
    def leverage(u):
        return 1/a.shape[1] + ((u@inv)*u).sum(-1)
    beta = inv@ac.transpose(0,2,1)@(t-t.mean(1,keepdims=True))[:,:,None]
    hat = leverage(ac)
    assert (hat<1).all()
    err = (t-t.mean(1,keepdims=True)-(ac@beta)[...,0])/np.sqrt(1-hat)
    pred = t.mean(1,keepdims=True)+((b-mu)@beta)[...,0]
    w = np.sqrt(1+leverage(b-mu))
    upper,lower = err.max(1,keepdims=True), -err.min(1,keepdims=True)
    assert (upper>0).all() and (lower>0).all()
    margin = pred-cut
    risk = abs(margin)/(w*np.where(margin>0,lower,upper))
    go = (pred-w*lower<=cut) & (pred+w*upper>cut)
    return pred,go,risk


def nearest(a,k):
    return np.argsort(np.argsort(a,axis=1,kind="stable"),axis=1) < k


def trial(d,name,part,perms=False):
    x,f = samples(d,name,part)
    raw = d.z[name+".392.b12"]
    h = (raw[None,:]-raw[part].mean(1,keepdims=True))/raw[part].std(1,keepdims=True) if part.shape[1]!=16 else raw[None,:]
    tx,tf,th = (training(u,part) for u in (x,f,h))
    cut = tf.max(1,keepdims=True)
    q,b,z = (u[:,16:] for u in (x,f,h))
    if perms:
        rng = np.random.default_rng(int(sha(("U03/"+name+d.product).encode())[:12],16))
        z = z[0,rng.random((256,z.shape[1])).argsort(1)]
    ref = b>cut
    delta = tf-tx
    quotas = {"range":((q+delta.min(1,keepdims=True)<=cut)&(q+delta.max(1,keepdims=True)>cut)).sum(1,keepdims=True),
              "band":(abs(q-tx.max(1,keepdims=True))<=1).sum(1,keepdims=True)}
    def pack(features,order,method,calls,pred):
        ans = np.where(calls,ref,pred>cut)
        result = stats(d,calls,ans,ref)
        result["blocks"] = 16*len(d.y)+7*result["calls"]
        result["lookups"] = (1+int(features=="x12"))*len(d.y)+result["calls"]
        result["preterminal_scalar_reads"] = (1+int(features=="x12"))*len(d.y)
        result["mae_pos"] = abs(pred-b)[:,d.y].mean(1)/6
        result["mae_normal"] = abs(pred-b)[:,~d.y].mean(1)/6
        return (features,order,method),result,calls,ans
    if not perms:
        for k,n in quotas.items():
            calls = nearest(abs(q-cut),n)
            yield pack("raw","distance",k,calls,q)
    for use in ([True] if perms else [False,True]):
        a,bq = tx[:,:,None], q[:,:,None]
        if use:
            a = np.stack([tx,th],axis=2)
            bq = np.stack(np.broadcast_arrays(q,z),axis=2)
        pred,go,priority = linear(a,bq,tf,cut)
        feat = "x12" if use else "x"
        yield pack(feat,"none","stop",np.zeros_like(go),pred)
        yield pack(feat,"tail","online",go,pred)
        for order,r in [("distance",abs(pred-cut)),("tail",priority)]:
            for k,n in quotas.items():
                calls = nearest(r,n)
                yield pack(feat,order,k,calls,pred)


def main():
    u1,u2,root,old = parents()
    assert read(u2)["parent"] == u1
    data = load(root,old)
    rows = []
    null = {}
    for name in ("7B","3B"):
        for p,d in data.items():
            expired()
            previous = read(u1,f"{p}-{name}.json")["policies"]
            original = {}
            for mode,part in [("base",FIT),("refit",np.array(list(combinations(range(16),14)))),("permute",FIT)]:
                for key,stats_,calls,alarm in trial(d,name,part,mode=="permute"):
                    feat,order,method = key
                    if mode=="base":
                        original[key] = calls,alarm
                        if method in ("range","band"):
                            assert calls.sum()==len(previous[method]["call"])
                        if method=="online" and feat=="x":
                            assert np.flatnonzero(calls).tolist()==previous["linear"]["call"]
                            assert np.flatnonzero(alarm).tolist()==previous["linear"]["alarm"]
                    base = original[key]
                    stats_["call_flips"] = (calls!=base[0]).sum(1)
                    stats_["alarm_flips"] = (alarm!=base[1]).sum(1)
                    nums = {k:np.mean(v) for k,v in stats_.items()}
                    for k in ("mae_pos","mae_normal"):
                        nums[k] *= 6
                    rows.append(dict(plan=name,product=p,mode=mode,feature=feat,order=order,method=method,**nums))
                    if mode=="permute":
                        slot = null.setdefault((name,order,method),[])
                        slot.append(stats_["mismatch"])
    total = sumby(rows,("plan","mode","feature","order","method"))
    for r in total:
        r["mae_pos"] /= 6
        r["mae_normal"] /= 6
        if r["feature"]=="x12" and r["mode"]=="base":
            v = np.sum(null[r["plan"],r["order"],r["method"]],axis=0)
            assert len(v)==256
            r.update(null_mean=v.mean(),null_min=v.min(),null_max=v.max(),null_better_equal=(v<=r["mismatch"]).mean())
        if r["plan"]=="7B" and r["mode"]!="permute":
            print(*(r[k] for k in ("mode","feature","order","method")),*(round(r[k],3) for k in ("calls","mismatch","tiny_miss","micro","fp")))
    table("u03-total.csv",total)
    table("u03-product.csv",rows)
    dump_metrics([metric("U03","six-dev",".".join(r[k] for k in ("feature","order","method")),"mismatch",
                         r["mismatch"],"count","u03-total.csv") for r in total if r["plan"]=="7B" and r["mode"]=="base"])
    save("summary.json",dict(source=root,parent=u1,products=list(data),modes=["base","refit","permute"],
                             n=506,features=["x","x12"],permutations=256,
                             cost="blocks and lookups, x12 uses one extra read and scalar transfer, no timing",
                             caution="range and band are matched batch quotas; only online is one-query adaptive"))


if __name__=="__main__":
    main()
