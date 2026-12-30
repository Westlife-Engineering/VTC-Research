"""H3. Evaluate actual type answers, within-menu evidence and both-menu robustness.

The two-menu success criterion requires both successes on the same image.
The J8 pair graph is secondary. No second pass or class prior is used here.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from .config import digest
from .inc_account import table
from .inc_label_stats import (CODES, MENU, NONE, ROLE, TESTS, binary_filter, evaluate,
                              get_weights, graph, load)
from .inc_stats import bootstrap


ARMS = ("SS","contrast","remove","sharp","phase","shuffle")
FLAGS = ("correct","rank1","concrete","invalid","bf16_tie","library_changed","first_correct",
         "library_correct","forced_tie")
FIELDS = FLAGS + ("gate","score","gap")
ONE = ("AK","HS","PS")


def records(root,data,hashes):
    folder = root/"summary/word-read"
    meta = folder/"audit.json"
    f = folder/"cases.csv"
    audit = json.loads(meta.read_bytes())
    assert digest(f)==audit["sha"][f.name] and tuple(audit["arms"])==ARMS
    hashes.update({str(p):digest(p) for p in (f,meta)})
    out = {}
    with f.open() as stream:
        for z in csv.DictReader(stream):
            m,a,role,i = z["menu"],z["arm"],z["role"],z["pair_id"]
            ref = data["qwen","SS",m,i,role]
            assert all(z[k]==ref[k] for k in ("menu_pair_id","truth_letter","truth","question_id",
                                           "code","batch","product","bin","model","camera"))
            assert int(z["correct"])==int(z["actual"]==z["truth"])
            assert int(z["invalid"])==int(z["actual"]=="invalid")
            assert z["truth"]==(z["code"] if role=="V" else NONE)
            p = np.array([float(z["logp_"+code]) for code in CODES])
            assert abs(np.exp(p).sum()-1)<1e-8
            j = CODES.index(z["code"])
            e = float(p[j]-np.logaddexp.reduce(np.delete(p,j)))
            gap = float(p[j]-np.delete(p,j).max())
            assert int(z["rank1"])==int(gap>0)
            if a=="SS":
                assert np.array_equal(p,ref["p"]) and all(z[k]==ref[k] for k in (
                   "actual","correct","bf16_tie","rank1","invalid","library_changed","gate"))
            key = "qwen",a,m,i,role
            assert key not in out
            out[key]=dict(z,p=p,score=e,gap=gap,concrete=int(z["actual"] in CODES),
                          library_correct=int(z["library"]==z["truth"]))
    assert len(out)==8640
    return out


def aggregate(data, keys, role, arm, menu):
    def get(k,m):
        return np.array([float(data["qwen",arm,m,i,role][k]) for i in keys])
    if menu in MENU:
        return {k:get(k,menu) for k in FIELDS}
    # For harms in either menu (normal specific answer, invalid or tie),
    # take the union. For correctness and V specificity, take intersection.
    fail = {"bf16_tie","invalid","library_changed","forced_tie"}
    if role=="N":
        fail.add("concrete")
    out = {}
    for k in FIELDS:
        x = np.stack([get(k,m) for m in MENU])
        out[k]=(x.max(axis=0) if k in fail else x.min(axis=0)) if k in FLAGS else x.mean(axis=0)
    return out


def interval(x):
    lo,hi=np.quantile(x[1:],(.025,.975))
    return dict(value=x[0],lo=lo,hi=hi)


def images(data,items):
    ids=sorted(items)
    p = sorted({z["product"] for z in items.values()})
    inv = np.array([p.index(items[i]["product"]) for i in ids])
    assert len(p)==18 and np.array_equal(np.bincount(inv),np.full(18,20))
    w = bootstrap(18,4000,42)
    means,ci,changes,by_code = [],[],[],[]
    for m in (*MENU,"joint"):
        for role in ROLE:
            scores = {a:aggregate(data,ids,role,a,m) for a in ARMS}
            for arm in ARMS:
                raw=scores[arm]
                key=dict(menu=m,arm=arm,role=role)
                means.append(dict(**key,n=len(ids),**{
                    k:int(a.sum()) if k in FLAGS else float(a.mean()) for k,a in raw.items()}))
                for ref in (["SS"] if arm!="SS" else [])+([v for v in ARMS[2:]] if arm=="contrast" else []):
                    for k,arr in raw.items():
                        delta=arr-scores[ref][k]
                        product=np.bincount(inv,delta)/20
                        vals=w@product/18
                        ci.append(dict(**key,reference=ref,metric=k,n=len(ids),**interval(vals),
                                   gain=int((delta>0).sum()),loss=int((delta<0).sum()),
                                   high=int((product>0).sum()),low=int((product<0).sum())))
                        if m=="joint" and ref=="SS" and k in ("correct","rank1","concrete"):
                            for t in np.flatnonzero(delta):
                                changes.append(dict(**key,metric=k,change=int(delta[t]),
                                            **items[ids[t]]))
                if role=="V":
                    for group in ("code","tokens","truth_letter","product"):
                        if group=="truth_letter" and m=="joint":
                            continue
                        val = [("one" if items[i]["code"] in ONE else "two") if group=="tokens"
                             else (data["qwen",arm,m,i,role]["truth_letter"] if group=="truth_letter"
                               else items[i][group]) for i in ids]
                        for label,n in sorted(Counter(val).items()):
                            mask = np.array(val)==label
                            by_code.append(dict(**key,group=group,label=label,n=n,
                                **{k:int(a[mask].sum()) if k in FLAGS else a[mask].mean()
                                    for k,a in raw.items()}))
    return means,ci,changes,by_code

def edges(data, graph_rows):
    products,inv,weights = get_weights(graph_rows)
    assert len(products)==18 and len(graph_rows)==355
    w=bootstrap(18,4000,42)
    result = []
    raw = {}
    for arm in ARMS:
        for m in MENU:
            z=evaluate(data,graph_rows,"qwen",arm,m)
            raw[arm,m]=np.array([[r[k] for k in TESTS] for r in z])
        raw[arm,"joint"]=np.minimum(*(raw[arm,m] for m in MENU))
        for m in (*MENU,"joint"):
            for j,k in enumerate(TESTS):
                x=raw[arm,m][:,j]
                y=raw["SS",m][:,j]
                value=np.bincount(inv,weights*x).mean()
                delta=w@np.bincount(inv,weights*(x-y))/18
                result.append(dict(arm=arm,menu=m,metric=k,n=len(x),hits=int(x.sum()),weighted=value,
                              added=int((x>y).sum()),dropped=int((x<y).sum()),
                              **{"vs_SS_"+key:val for key,val in interval(delta).items()}))
    return result


def run(root,out):
    from .runlog import write_json
    assert not out.exists()
    data,items,by,hashes=load(root)
    graph_rows=graph(items,by,binary_filter(root,hashes))
    obs=records(root,data,hashes)
    means,ci,changes,strata=images(obs,items)
    graph_measures=edges(obs,graph_rows)
    for name in ("main","images"):
        audit=root/"summary/label-stats/audit.json"
        f=audit.with_name(name+".csv")
        assert json.loads(audit.read_bytes())["sha"][f.name]==digest(f)
        hashes.update({str(p):digest(p) for p in (audit,f)})
        with f.open() as stream:
            for z in csv.DictReader(stream):
                if z["arm"]!="SS" or z["model"]!="qwen":
                    continue
                ref=dict(arm="SS",menu=z["menu"])
                if name=="main":
                    if z["subset"]!="all":
                        continue
                    y,=[q for q in graph_measures if all(q[k]==v for k,v in ref.items())
                        and q["metric"]==z["metric"]]
                    assert y["hits"]==int(z["count"]) and abs(y["weighted"]-float(z["weighted"]))<1e-10
                else:
                    y,=[q for q in means if all(q[k]==v for k,v in ref.items()) and q["role"]==z["role"]]
                    assert all(y[k]==int(z[k]) for k in ("rank1","correct"))
    out.mkdir()
    for name,rows in (("main",means),("ci",ci),("changes",changes),("edges",graph_measures),
                      ("strata",strata)):
        if rows:
            table(out/(name+".csv"),rows)
    write_json(out/"audit.json",dict(code=digest(__file__),source=str(root),inputs=hashes,
         sha={p.name:digest(p) for p in out.glob("*.csv")},draws=4000,seed=42,n=360,
         changes=len(changes),note="Joint means both menus correct on the same image. Normal "
         "concrete misanswers, invalids and ties use either menu. Gate/score/gap average menus. "
         "N ranking refers to the paired V code as a diagnostic. Joint edge criteria follow J8."))
    print(len(means),len(ci),len(graph_measures),len(changes))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
