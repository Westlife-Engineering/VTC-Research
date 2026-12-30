"""J4. Does removing the same part disproportionately damage QS evidence?

Within each product, camera and area bin, compare the change in the
visible-minus-normal QS score on missing parts with the same statistic
on all other defects. Weight by overlap, without choosing which cases to
keep. An unadjusted summary and a camera-only sensitivity remain separate.
"""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .config import digest
from .inc_account import table
from .inc_stats import bootstrap
from .runlog import write_json


DESIGN = (("product","camera","bin"),("product","camera"))
SUBSETS = ("ALL","QS","other","ZW","HS","PS","AK","CH","BX")
ARMS = ("base","self","cross","normal","rotated")
CONTROLS = ("base","cross","normal","rotated")


def overlap(items,columns):
    groups = defaultdict(lambda: ([],[]))
    for i,z in enumerate(items):
        grp = tuple(z[k] for k in columns)
        groups[grp][int(z["code"]!="QS")].append(i)
    rows = []
    for k,(qs,other) in sorted(groups.items()):
        if qs and other:
            rows.append((k,qs,other,min(len(qs),len(other))))
    return rows


def matched(items,columns):
    blocks = overlap(items,columns)
    assert blocks
    w = np.zeros(len(items))
    labels = []
    for k,qs,other,size in blocks:
        w[qs] = size/len(qs)
        w[other] = -size/len(other)
        labels.append(dict(match="+".join(columns),**dict(zip(columns,k)),n_qs=len(qs),
                           n_other=len(other),weight=size))
    assert np.isclose(w.sum(),0)
    return w,labels


def resample(names,w):
    """Each included product is one cluster. Empty strata never become donors."""
    products,g = np.unique(names,return_inverse=True)
    if len(products)<2:
        times = np.ones((1,len(names)))
    else:
        times = bootstrap(len(products),4000,42)[:,g]
    coef = times*w
    den = np.maximum(coef,0).sum(1)
    assert (den>0).all()
    return coef/den[:,None], products


def summarize(values,weights):
    estimate = weights @ values
    point = float(estimate[0])
    if len(estimate)>1:
        lo,hi = np.quantile(estimate[1:],[.025,.975])
        return dict(value=point,lo=lo,hi=hi,draws=len(estimate)-1)
    return dict(value=point,lo="",hi="",draws=0)


def slices(items):
    for name in SUBSETS:
        keep = np.array([name=="ALL" or z["code"]==name or (name=="other" and z["code"]!="QS")
                         for z in items])
        if keep.any():
            yield name,keep.astype(float)
    for match in DESIGN:
        w,labels = matched(items,match)
        yield "QS-other|"+"+".join(match),w


def describe(z,weights):
    """Compare control minus self-fill. Report raw counts on unweighted subsets."""
    vals = summarize(z,weights)
    if np.all(weights[0]>0):
        vals.update(positive=int((z>0).sum()),negative=int((z<0).sum()),zero=int((z==0).sum()))
    return vals

def assemble(path):
    with path.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    items,values = {},defaultdict(dict)
    for z in records:
        model,a,i,side = z["model"],z["arm"],z["pair_id"],z["side"]
        assert a in ARMS and side in ("N","V")
        row = {k:z[k] for k in ("pair_id","product","camera","code","bin")}
        assert items.setdefault(i,row)==row
        assert i not in values[model,a,side]
        values[model,a,side][i] = z
    ids = sorted(items)
    assert len(ids)==360 and all(sorted(v)==ids for v in values.values())
    models = sorted({k[0] for k in values})
    assert models==["ad","qwen"]
    raw = defaultdict(dict)
    for model in models:
        for a in ARMS:
            by = {}
            for side in ("V","N"):
                v = values[model,a,side]
                for k in ("correct","rank1","gate","invalid","QS","HS","ZW","PS","E","QS_HS","QS_PS"):
                    by[side+"_"+k] = np.asarray([float(v[i][k]) for i in ids])
            for k in ("gate","QS","HS","ZW","PS","E","QS_HS","QS_PS"):
                by["D_"+k] = by["V_"+k]-by["N_"+k]
            raw[model][a] = by
    return [items[i] for i in ids],raw

def run(folder,out):
    assert not out.exists()
    source = folder/"cases.csv"
    audit = folder/"audit.json"
    meta = json.loads(audit.read_bytes())
    assert meta["sha"]["cases.csv"] == digest(source)
    items,raw = assemble(source)
    groups = []
    for match,count in zip(DESIGN,(41,75)):
        _,labels = matched(items,match)
        assert sum(z["weight"] for z in labels)==count
        groups.extend(labels)
    data = []
    for label,w in slices(items):
        idx, = np.nonzero(w)
        weights,products = resample([items[i]["product"] for i in idx],w[idx])
        info = dict(subset=label,n=len(idx),mass=int(round(np.maximum(w,0).sum())),products=len(products))
        for a in CONTROLS:
            for k in raw["ad"][a]:
                if k not in ("D_QS","D_E","V_QS","N_QS","V_correct","N_correct","V_rank1",
                             "V_gate","N_gate","V_invalid","N_invalid","D_QS_HS","D_QS_PS","D_ZW","D_HS"):
                    continue
                common = {}
                for model,t in raw.items():
                    d = (t[a][k]-t["self"][k])[idx]
                    common[model] = d
                    data.append(dict(info,model=model,control=a,metric=k,**describe(d,weights)))
                diff = common["ad"]-common["qwen"]
                data.append(dict(info,model="ad-qwen",control=a,metric=k,**describe(diff,weights)))
    out.mkdir()
    table(out/"effects.csv",data)
    table(out/"overlap.csv",groups)
    write_json(out/"audit.json",dict(module=digest(__file__),source=str(source),cases=digest(source),
        previous=digest(audit),sha={p.name:digest(p) for p in out.glob("*.csv")},seed=42,
        definition="Control minus self. Positive D_QS means self reduced the QS contrast. "
        "Within common strata, subtract the mean on other defects from the mean on QS and "
        "weight strata by min(nQS, nOther). Resample represented products jointly. "
        "Differences across models are descriptive. Interventions do not assign new truth."))
    print(len(data),"estimates",len(groups),"strata")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder","out"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
