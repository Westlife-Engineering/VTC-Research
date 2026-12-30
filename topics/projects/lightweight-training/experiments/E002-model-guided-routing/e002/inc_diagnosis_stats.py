"""Joint, matched product uncertainty with refitted score gates (F6/F7 and P9/P10).

Rebuild all score decisions, using shared multiplicities for each product
in bootstrap replicates. A repeated product is never in its own calibration pool.
For the frozen policy the external moments and cutoffs stay fixed.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .config import digest
from .inc_account import table
from .inc_diagnosis import SUPS, QUADS, controls, orient, answers, rows
from .inc_fuse import cohort, sha
from .inc_fuse_stats import decisions
from .inc_stats import bootstrap
from .runlog import write_json

COMP = {"m":("margin",),"m+h16":("margin","h16"),"m+g16":("margin","g16"),
        "gg":("g16","g24")}


def index(file, hashes, arms, folds=False):
    cache = defaultdict(dict)
    data, meta = rows(file, hashes)
    for z in data:
        a,m = z["arm"],z["method"]
        if not (a in arms and m in ("m","m+h16","m+g16")) and (a,m)!=("geometry","gg"):
            continue
        key = (z["policy"],a,m,z["support"])
        if folds:
            means,sd = json.loads(z["means"]),json.loads(z["sd"])
            assert len(means)==len(sd)==len(COMP[m])
            z.update(m_mean=means[0],m_sd=sd[0],d_mean=means[-1],d_sd=sd[-1])
            item = z["batch"],z["product"]
        else:
            for side in ("v","n"):
                z["margin_"+side] = z[COMP[m][0]+"_"+side]
                z["strength_"+side] = z[COMP[m][-1]+"_"+side]
            item = z["pair_id"]
        assert item not in cache[key]
        cache[key][item] = z
    return cache,meta["manifest"]


def gate(flags, mask, valid):
    ok = np.asarray(mask,dtype=bool)
    applies = np.asarray(valid,dtype=bool)
    return flags & ok[None,:] & applies[None,:], applies


def semantic(arms, sup, a, ids, base, info, alert, fp):
    """Get full side information without conditioning on the original alert."""
    valid = np.ones(len(ids),dtype=bool)
    source = arms[0] if a=="geometry" else a
    vs = [info.get((sup,i,source,"V")) for i in ids]
    ok = np.array([r is not None for r in vs])
    def mask(k):
        return np.array([bool(r and r[k]==r["truth"]) for r in vs])
    tests = {"alarm":(alert,valid),"fp":(fp,valid),"located":gate(alert,mask("forced"),ok)}
    if a!="geometry":
        ns = [info[sup,i,source,"N"] for i in ids]
        choices = [base[sup,i,a] for i in ids]
        type_ok = np.array([bool(c["V_type_truth"]) for c in choices])
        typed = np.array([c["V_type"]=="1" for c in choices])
        tests.update(fp_native=gate(fp,[r["actual"] in QUADS for r in ns],valid),
                     type_correct=gate(alert,typed,type_ok),raw_loc=gate(alert,mask("model"),ok),
                     gated_loc=gate(alert,mask("vote"),ok))
        for name,k in (("located","forced"),("raw","model"),("gated","vote")):
            tests[name+"_joint"] = gate(alert,mask(k)&typed,type_ok&ok)
    return tests


def combine(t1,t2):
    assert t1.keys()==t2.keys()
    result = {}
    for k,(x,v) in t1.items():
        y,u = t2[k]
        assert np.array_equal(v,u)
        result[k] = (x|y if k.startswith("fp") else x&y,v)
    return result


def compact(tests, mult, valid):
    output = {}
    for name,(bits,mask) in tests.items():
        den = mult @ mask.astype(np.int64)
        num = np.einsum("di,di->d",mult,bits,dtype=np.int64)
        assert (num<=den).all() and den[0]>0
        rates = np.divide(num,den,out=np.full(len(den),np.nan),where=(den>0)&valid)
        output[name] = rates, bits[0].copy(), mask
    return output


def comparisons(samples, refs):
    for (p,s,t,a,m), group in samples.items():
        against = [("", "")]
        against += [(r,m) for r in refs if r!=a and a!="geometry"]
        if m in ("m+g16","m+h16"):
            against.extend([(a,"m"), ("geometry","gg"),("q16.pool","m")])
        if m=="m+g16":
            against.append((a,"m+h16"))
        for b,k in dict.fromkeys(against):
            control = samples.get((p,s,t,b,k),{})
            assert not b or control
            for name,(y,point,mask) in group.items():
                if b and name not in control:
                    continue
                info = dict(policy=p,support=s,target=t,arm=a,method=m,reference=b,ref_method=k,
                            metric=name,n=int(mask.sum()),count=int(point.sum()),value=y[0])
                diff = y
                if b:
                    old,original,present = control[name]
                    assert np.array_equal(mask,present)
                    diff = y-old
                    info.update(ref_count=int(original.sum()),added=int((point & ~original).sum()),
                                dropped=int((original & ~point).sum()))
                lo,hi = np.nanpercentile(diff[1:],[2.5,97.5])
                yield dict(info,contrast=diff[0],lo=lo,hi=hi,valid_draws=int(np.isfinite(diff[1:]).sum()))

def run(root, cases, arms, refs, fuse, diagnosis, out, draws, seed):
    assert not out.exists() and "q16.pool" in arms and set(refs)<=set(arms)
    hashes, samples = {}, {}
    pairs,_,manifest = cohort(root/"dataset/data",hashes)
    base, geo = controls(root, cases, arms, pairs, manifest, hashes)
    q = answers(root/"dataset/data", hashes, pairs)
    info,_ = orient(base,geo,q,pairs)
    signals,revision = index(fuse/"cases.csv",hashes,arms)
    folds,foldrevision = index(fuse/"folds.csv",hashes,arms,folds=True)
    assert set(folds)==set(signals) and revision==foldrevision==manifest
    accepted = {}
    data, meta = rows(diagnosis/"cases.csv",hashes)
    assert meta["manifest"] == manifest
    for x in data:
        k = x["policy"], x["arm"], x["method"], x["support"]
        if k in signals:
            at = (*k,int(x["target"]),x["pair_id"])
            assert at not in accepted
            accepted[at] = x
    ids = sorted(pairs)
    assert len(accepted)==2*len(ids)*len(signals)
    categories, g = np.unique([pairs[i]["product"] for i in ids],return_inverse=True)
    assert len(categories)==18
    weights = bootstrap(len(categories),draws,seed)
    mult = weights[:,g]
    for p,a,m in sorted({k[:3] for k in signals}):
        both = {}
        for sup in SUPS:
            k = p,a,m,sup
            assert set(signals[k])==set(ids)
            group = [signals[k][i] for i in ids]
            assert all(r["product"]==pairs[i]["product"] and r["batch"]==pairs[i]["batch"]
                       and r["support_view"]==pairs[i]["support"][sup] for i,r in zip(ids,group))
            flags, valid = decisions(group, folds[k], g, weights, "m" if m=="m" else "z",
                                     "parent" if p=="frozen" else "batch")
            for j,t in ((0,10),(2,5)):
                tests = semantic(arms,sup,a,ids,base,info,flags[:,:,j],flags[:,:,j+1])
                prior = [accepted[(*k,t,i)] for i in ids]
                for name,(b,mask) in tests.items():
                    assert all((str(int(val)) if good else "")==e[name]
                               for e,val,good in zip(prior,b[0],mask)), (k,t,name)
                samples[p,sup,t,a,m] = compact(tests,mult,valid)
                if sup=="R1":
                    both[t] = tests,valid
                else:
                    ref,ok = both[t]
                    samples[p,"joint",t,a,m] = compact(combine(ref,tests),mult,valid&ok)
    estimates = list(comparisons(samples, refs))
    assert all(np.isfinite(x["contrast"]) and x["valid_draws"] for x in estimates)
    out.mkdir(parents=True)
    table(out/"ci.csv",estimates)
    write_json(out/"audit.json",dict(module=digest(__file__),inputs=hashes,revision=manifest,
        draws=draws,seed=seed,weights_sha=sha(weights.tobytes()),arms=arms,refs=refs,n=len(ids),
        point_checked=len(accepted),definition="Both successes or either false positive for joint. "
        "Draw products with multiplicities shared across arms and supports, refit all batch thresholds. "
        "Frozen external gate fixed. Percentile intervals, exploratory.",
        sha={"ci.csv":digest(out/"ci.csv")}))
    print(len(estimates), "estimates", len(accepted),"point checks", min(x["valid_draws"] for x in estimates))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root","fuse","diagnosis","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--arms",nargs="+",required=True)
    p.add_argument("--refs",nargs="+",required=True)
    p.add_argument("--cases",type=Path,nargs="+",required=True)
    p.add_argument("--draws",type=int,default=4000)
    p.add_argument("--seed",type=int,default=42)
    run(**vars(p.parse_args()))
