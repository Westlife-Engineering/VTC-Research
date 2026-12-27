"""U02. Exact expectation over deleted training pairs or random dev maximum cut."""
import itertools
from math import comb
import csv
import numpy as np
from common import expired, parent_file, save
from scorecard import parents, read, table, metric, dump_metrics
from stopping.bounds import PLANS, FIT, load, samples, training, predict, donor, sumby


def maximum_distribution(d,f,m=14):
    """The column of a normal query excludes that query from the m-draw pool."""
    assert f.shape == (1,len(d.y))
    ix = np.flatnonzero(~d.y)
    ids = ix[np.argsort(f[0,ix],kind="stable")]
    n = len(ids)
    assert n>m
    w = np.zeros((n,len(d.y)))
    for i,j in enumerate(ids):
        w[i] = comb(i,m-1)/comb(n,m)
        w[i,ids[:i]] = (comb(i-1,m-1) if i else 0)/comb(n-1,m)
        w[i,ids[i+1:]] = comb(i,m-1)/comb(n-1,m)
        w[i,j] = 0
    t = f[0,ids,None]
    expected = np.array([comb(int((f[0,ids]<v).sum()),m)/comb(n-int(not label),m)
                         for v,label in zip(f[0],d.y,strict=True)])
    assert np.allclose(w.sum(0),1,rtol=0,atol=1e-12)
    assert np.allclose(((f>t)*w).sum(0),expected,rtol=0,atol=1e-12)
    if len(set(t[:,0])) == n:
        assert abs(expected[ix].mean()-1/(m+1)) < 1e-12
    return t,w


def scenario(d,name,mode,foreign):
    part = FIT if mode in ("base","m14") else np.array(list(itertools.combinations(range(16),14)))
    fit = part if mode == "refit" else FIT
    x,f = samples(d,name,fit)
    tx,tf = training(x,fit),training(f,fit)
    if mode == "m14":
        cut,w = maximum_distribution(d,f[:,16:])
    else:
        cut = training(np.broadcast_to(f,(len(part),f.shape[1])),part).max(1,keepdims=True)
        w = np.full((len(part),len(d.y)), 1/len(part))
    q = f[:,16:]
    ref = q>cut
    for method,go,pred in predict(x[:,16:],tf,tx,cut,foreign):
        assert go.shape == ref.shape == pred.shape == w.shape
        ans = np.where(go,ref,pred)
        yield method,go,ans,ref,w


def evaluate(d,a,b,ref,w,base):
    y,t = d.y,d.tiny
    s,h = base
    miss,extra = ref & ~b, ~ref & b
    cases = {"calls":a,"normal_calls":a & ~y,"pos_calls":a & y,"tiny_calls":a & t,
             "miss":miss,"extra":extra,"pos_miss":miss & y,"pos_extra":extra & y,
             "tiny_miss":miss & t,"tiny_extra":extra & t,"cleared":miss & ~y,"added":extra & ~y,
             "tp":b & y,"micro":b & t,"fp":b & ~y,"mismatch":miss|extra,
             "call_flips":a!=s,"alert_flips":b!=h,"micro_flip":(b!=h)&t,"fp_flip":(b!=h)&~y}
    fields = {k:(w*v).sum() for k,v in cases.items()}
    for event,z in (("call",a),("alarm",b)):
        p = (z*w).sum(0)
        fields[event+"_between"] = (2*p*(1-p)).clip(0,1).sum()
    fields["micro_rate"] = fields["micro"]/t.sum()/6
    fields["fp_rate"] = fields["fp"]/(~y).sum()/6
    return fields


def main():
    u1,root,trial = parents()
    assert read(u1)["source"] == root and read(u1)["fixed"] == trial
    data = load(root,trial)
    by_product = []
    for name in PLANS:
        for p,d in data.items():
            expired()
            other = donor(data,name,p)
            baseline = {}
            source = read(u1,f"{p}-{name}.json")
            assert d.ids[16:] == source["ids"]
            for mode in ("base","cut","refit","m14"):
                for method,a,b,ref,w in scenario(d,name,mode,other):
                    if mode == "base":
                        entry = source["policies"][method]
                        assert np.flatnonzero(a).tolist()==entry["call"] and np.flatnonzero(b).tolist()==entry["alarm"]
                        baseline[method] = a,b
                    result = evaluate(d,a,b,ref,w,baseline[method])
                    by_product.append(dict(plan=name,mode=mode,method=method,product=p,
                                           **{k:v*(6 if k.endswith("_rate") else 1) for k,v in result.items()}))
    total = sumby(by_product,("plan","mode","method"))
    for r in total:
        for k in ("micro_rate","fp_rate"):
            r[k] /= 6
        assert abs(r["miss"]-r["pos_miss"]-r["cleared"]) < 1e-9
        if r["plan"]=="7B":
            print(r["mode"],r["method"],*(round(r[k],3) for k in ("calls","call_flips","call_between","mismatch","tiny_miss","micro","fp")))
    with parent_file(trial,"delete.csv").open() as f:
        old = {q["arm"]:q for q in csv.DictReader(f) if q["delete"]=="2"}
    by = {r["method"]:r for r in total if r["plan"]=="7B" and r["mode"]=="refit"}
    for key in ("micro","fp","micro_flip","fp_flip"):
        assert abs(by["full"][key]-float(old["b16_23"][key])) < 1e-9
    for key in ("calls","call_flips"):
        assert abs(by["band"][key]-float(old["band16_23"][key])) < 1e-9
    table("u02-total.csv",total)
    table("u02-product.csv",by_product)
    dump_metrics([metric("U02","six-dev",k,"refit_disagreement",v["mismatch"],"count","u02-total.csv") for k,v in by.items()])
    save("summary.json",dict(parent=u1,source=root,products=list(data),n=506,
         modes=["base", "cut: max of retained 14 only", "refit: recompute all own-product parameters on retained 14",
                "m14: random same-domain developer cut; normal query excluded"],
         flips="vs original 16",between="Expected changes across two independent draws",
         fixed="foreign donor values always use all 16 other-product training normals",trials=120))


if __name__ == "__main__":
    main()
