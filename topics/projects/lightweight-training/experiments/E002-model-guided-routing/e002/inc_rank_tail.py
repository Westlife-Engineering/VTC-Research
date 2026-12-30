"""Diagnose the discrepancy between within-product AUC and low-FP hit rates.

The highest-scoring negatives are defined anew for each arm. This is a
decomposition of a descriptive statistic, not a fitted operating point.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .config import digest
from .inc_account import table
from .inc_score import auc
from .inc_stats import bootstrap
from .runlog import write_json


def parts(v,n):
    assert v.shape==n.shape and v.ndim==1 and len(v)%20==0 and len(v)
    assert np.isfinite(v).all() and np.isfinite(n).all()
    top = np.sort(n)[::-1]
    m = (v[:,None]>top)+0.5*(v[:,None]==top)
    out = dict(auc=float(m.mean()))
    assert np.isclose(out["auc"],auc(v,n))
    for k in (5,10):
        h = len(n)*k//100
        hi,rest = m[:,:h].mean(),m[:,h:].mean()
        out["top"+str(k)] = float(hi)
        out["rest"+str(k)] = float(rest)
        assert np.isclose((h*hi+(len(n)-h)*rest)/len(n),out["auc"])
    return out


def run(folder,out,arms,refs):
    assert not out.exists() and set(refs)<=set(arms) and len(set(arms))==len(arms)
    file = folder/"cases.csv"
    proof = folder/"audit.json"
    assert digest(file)==json.loads(proof.read_bytes())["sha"][file.name]
    records,rows,summary,sources = defaultdict(dict),[],[],[proof,file]
    with file.open(newline="") as fin:
        for z in csv.DictReader(fin):
            a = z["arm"]
            if a.removesuffix(".r2") not in arms:
                continue
            by = records[a,z["product"]]
            assert z["pair_id"] not in by
            by[z["pair_id"]] = float(z["v"]),float(z["n"])
    groups = sorted(set(g for a,g in records))
    assert len(groups)==18
    weights = bootstrap(len(groups),4000,42)/len(groups)
    for j,s in enumerate(("",".r2"),1):
        estimates = folder/f"paired{j}.csv"
        with estimates.open(newline="") as fin:
            prior = {z["arm"]:float(z["value"]) for z in csv.DictReader(fin)
                     if not z["reference"] and z["metric"]=="within_auc"}
        sources.append(estimates)
        key = {}
        for a in arms:
            parts_by_group = []
            for g in groups:
                by = records[a+s,g]
                assert by.keys()==records[arms[0],g].keys()
                v,n = np.array(list(by.values())).T
                obj = parts(v,n)
                rows.append(dict(support=f"R{j}",arm=a,product=g,n=len(v),**obj))
                parts_by_group.append(obj)
            key[a] = {k:np.array([t[k] for t in parts_by_group]) for k in parts_by_group[0]}
            assert np.isclose(key[a]["auc"].mean(),prior[a+s])
        for a in arms:
            for ref in refs:
                if ref==a:
                    continue
                for m in key[a]:
                    d = key[a][m]-key[ref][m]
                    delta = weights@d
                    lo,hi = np.quantile(delta[1:],[.025,.975])
                    summary.append(dict(arm=a,reference=ref,support=f"R{j}",metric=m,
                        value=key[a][m].mean(),reference_value=key[ref][m].mean(),
                        contrast=delta[0],lo=lo,hi=hi,higher=int((d>1e-10).sum()),lower=int((d< -1e-10).sum())))
    out.mkdir()
    table(out/"main.csv",summary)
    table(out/"product.csv",rows)
    write_json(out/"audit.json",dict(module=digest(__file__),inputs={str(f):digest(f) for f in sources},
        sha={p.name:digest(p) for p in out.glob("*.csv")},arms=arms,refs=refs,draws=4000,seed=42))
    print(len(rows),"product scores",len(summary),"contrasts")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("folder","out"):
        p.add_argument("--"+field,type=Path,required=True)
    for field in ("arms","refs"):
        p.add_argument("--"+field,nargs="+",required=True)
    run(**vars(p.parse_args()))
