"""U04. Can the outermost observed early/late crossings transfer to another product?"""
from itertools import combinations
import numpy as np
from common import expired,save
from scorecard import dump_metrics,metric,parents,read,table
from stopping.bounds import FIT,PLANS,load,samples,training,sumby
from stopping.sensitivity import evaluate,maximum_distribution

DELETE = np.array(list(combinations(range(16),14)))


def crossing(x,f,t):
    delta = x-t
    disagree = (x>t)!=(f>t)
    left = np.where(disagree & (x<=t),-delta,-np.inf).max(1,keepdims=True)
    right = np.where(disagree & (x>t),delta,-np.inf).max(1,keepdims=True)
    return np.hstack((left,right))


def observations(a,b,part):
    # No label fields are passed to the width estimator.
    def normalize(z):
        if part.shape[1]==16:
            return z[None,:]
        return (z[None,:]-z[part].mean(1,keepdims=True))/z[part].std(1,keepdims=True)
    x = normalize(a)
    f = (x+normalize(b))/2
    t = training(f,part).max(1,keepdims=True)
    return crossing(x[:,16:],f[:,16:],t)


def teach(pool,name):
    bank = {}
    for p,d in pool.items():
        a,b = (d.z[k] for k in PLANS[name])
        current = observations(a,b,FIT)
        worst = np.vstack((current,observations(a,b,DELETE))).max(0)
        err = .5*(b-a)[16:]
        bank[p] = dict(teacher=current[0],drift=worst,residual=np.array([err.max(),-err.min()]))
    return bank


def policy(x,t,width):
    left,right = width[...,0:1],width[...,1:2]
    return np.where(x<=t,t-x<=left,x-t<=right)


def main():
    u1,u2,u3,root,old = parents()
    assert read(u2)["parent"]==u1 and read(u3)["parent"]==u1
    data = load(root,old)
    rows,teachers = [],[]
    for name in PLANS:
        all_scores = teach(data,name)
        for p,d in data.items():
            expired()
            widths = {k:np.stack([v[k] for prod,v in all_scores.items() if prod!=p]).max(0)
                      for k in ("teacher","drift","residual")}
            assert all(np.isfinite(v).all() for v in widths.values())
            for key in ("teacher","drift"):
                widths[key+"_sym"] = np.repeat(widths[key].max(),2)
            widths["center"] = np.ones(2)
            for key,v in {**widths,"oracle":all_scores[p]["teacher"]}.items():
                teachers.append(dict(plan=name,product=p,rule=key,left=v[0] if np.isfinite(v[0]) else None,
                                     right=v[1] if np.isfinite(v[1]) else None))
            baseline = {}
            for mode in ("base","refit","m14"):
                idx = DELETE if mode=="refit" else FIT
                xx,ff = samples(d,name,idx)
                q,f = xx[:,16:],ff[:,16:]
                if mode=="m14":
                    t,w = maximum_distribution(d,f)
                else:
                    t = training(ff,idx).max(1,keepdims=True)
                    w = np.full_like(q,1/len(idx))
                truth = f>t
                options = dict(widths)
                if mode!="m14":
                    pair = crossing(q,f,t)
                    options["oracle"] = pair
                    options["oracle_sym"] = pair.max(1,keepdims=True).repeat(2,axis=1)
                for key,interval in options.items():
                    act = policy(q,t,interval)
                    alarm = np.where(act,truth,q>t)
                    if key.startswith("oracle"):
                        assert np.array_equal(alarm,truth)
                    if mode=="base":
                        baseline[key] = act,alarm
                    results = evaluate(d,act,alarm,truth,w,baseline[key])
                    if mode!="m14":
                        k = act.sum(1,keepdims=True)
                        nearest = abs(q-t).argsort(axis=1,kind="stable").argsort(axis=1)<k
                        different = (q>t)!=truth
                        results["nearest_disagreement"] = float((~nearest&different).sum(1).mean())
                        results["shuffle_disagreement"] = float((different*(1-k/q.shape[1])).sum(1).mean())
                    for k in ("micro_rate","fp_rate"):
                        results[k] *= 6
                    rows.append(dict(plan=name,product=p,mode=mode,method=key,**results))
    total = sumby(rows,("plan","mode","method"))
    for r in total:
        for k in ("micro_rate","fp_rate"):
            r[k] /= 6
        if r["plan"]=="7B":
            print(r["mode"],r["method"],*(round(r[k],3) for k in ("calls","mismatch","tiny_miss","micro","fp")))
    table("u04-width.csv",teachers)
    table("u04-product.csv",rows)
    table("u04-total.csv",total)
    dump_metrics([metric("U04","six-dev",r["method"],"mismatch",r["mismatch"],"count","u04-total.csv")
                  for r in total if r["plan"]=="7B" and r["mode"]=="base"])
    save("summary.json",dict(source=root,products=list(data),n=506,plans=PLANS,
         training="other five products' development score pairs without labels; own trainfit threshold",
         drift="outermost current or delete-two crossing among donors",
         oracle="retrospective, requires target full decisions; no use in other arms"))


if __name__=="__main__":
    main()
