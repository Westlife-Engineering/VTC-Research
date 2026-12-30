"""Paired marginal value of the language-model margin over the g16-only alarm.

These are additional contrasts of the frozen F7 policies, not new thresholds.
Use one product draw stream for both independent support runs.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .config import digest
from .inc_account import table
from .inc_fuse import cohort
from .inc_fuse_stats import METRICS, bootstrap, decisions
from .inc_strength import checked
from .runlog import write_json

DEFAULT = ("core12.pool","core12.avg64","q16.pool","late24.pool","late24.avg64","late24.avg144","q16.full","full.full")
PARTS = {"g16":("g16",),"gg":("g16","g24"),"m+g16":("margin","g16")}


def load(folder, hashes, arms, folds):
    groups=defaultdict(dict)
    with checked(folder,"folds.csv" if folds else "cases.csv",hashes).open() as f:
        for z in csv.DictReader(f):
            a,m=z["arm"],z["method"]
            if not ((a=="geometry" and m in ("gg","g16")) or (a in arms and m=="m+g16")):
                continue
            key = z["policy"],a,m,z["support"]
            if folds:
                i = z["batch"],z["product"]
                mean,sd = json.loads(z["means"]),json.loads(z["sd"])
                assert len(mean)==len(sd)==len(PARTS[m])
                z.update(m_mean=mean[0],d_mean=mean[-1],m_sd=sd[0],d_sd=sd[-1])
            else:
                i = z["pair_id"]
                for side in ("v","n"):
                    z["margin_"+side] = z[PARTS[m][0]+"_"+side]
                    z["strength_"+side] = z[PARTS[m][-1]+"_"+side]
            assert i not in groups[key]
            groups[key][i]=z
    return groups


def run(root,out,arms,draws=4000):
    assert not out.exists()
    f = root/"summary/geom-fuse"
    h = {}
    pairs,_,manifest = cohort(root/"dataset/data",h)
    assert json.loads((f/"audit.json").read_bytes())["manifest"]==manifest
    cases,folds = (load(f,h,arms,k) for k in (False,True))
    assert set(cases)==set(folds)
    ids=sorted(pairs)
    products,g = np.unique([pairs[i]["product"] for i in ids],return_inverse=True)
    w=bootstrap(18,draws,42)
    mult=w[:,g]
    den=mult.sum(1)
    assert len(products)==18 and np.all(den==len(ids))
    bag={}
    for p,a,m in sorted(set(k[:3] for k in cases)):
        streams = []
        for sup in ("R1","R2"):
            key = p,a,m,sup
            group = [cases[key][i] for i in ids]
            assert len(group)==len(cases[key]) and all(z["batch"]==pairs[i]["batch"] and
                    z["product"]==pairs[i]["product"] and z["support_view"]==pairs[i]["support"][sup]
                    for i,z in zip(ids,group))
            flags,valid=decisions(group,folds[key],g,w,"m" if m=="g16" else "z",
                                  "parent" if p=="frozen" else "batch")
            streams.append((flags,valid))
        (u,v),(t,r) = streams
        both = u&t
        both[:,:,1::2] = u[:,:,1::2]|t[:,:,1::2]
        for s,(x,ok) in zip(("R1","R2","joint"),(*streams,(both,v&r))):
            count = (mult@x[0]) if len(x)==1 else np.einsum("di,dij->dj",mult,x,dtype=np.int64)
            rates = np.where(ok[:,None],count/den[:,None],np.nan)
            bag[p,a,m,s] = rates,x[0].copy()
    results=[]
    for (p,a,m,s),(y,acts) in bag.items():
        if m=="g16":
            continue
        ref,base = bag[p,"geometry","g16",s]
        for j,name in enumerate(METRICS):
            d = y[:,j]-ref[:,j]
            hi,lo = np.nanquantile(d[1:],[.975,.025])
            pos,neg = acts[:,j]&~base[:,j],base[:,j]&~acts[:,j]
            assert int(acts[:,j].sum()-base[:,j].sum())==pos.sum()-neg.sum()
            results.append(dict(policy=p,support=s,arm=a,method=m,reference="g16",metric=name,
                                n=len(ids),value=int(acts[:,j].sum()),control=int(base[:,j].sum()),
                                added=int(pos.sum()),dropped=int(neg.sum()),contrast=d[0],lo=lo,hi=hi,
                                valid_draws=int(np.isfinite(d[1:]).sum())))
    assert len(results)==len(set(k[0] for k in cases))*(len(arms)+1)*3*4
    out.mkdir()
    table(out/"main.csv",results)
    write_json(out/"audit.json",dict(inputs=h,code=digest(__file__),n=len(ids),seed=42,draws=draws,arms=arms,
                        sha={"main.csv":digest(out/"main.csv")},manifest=manifest))
    print(len(results),min(z["valid_draws"] for z in results))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("root","out"):
        ap.add_argument("--"+k,type=Path,required=True)
    ap.add_argument("--arms",nargs="+",default=DEFAULT)
    ap.add_argument("--draws",type=int,default=4000)
    run(**vars(ap.parse_args()))
