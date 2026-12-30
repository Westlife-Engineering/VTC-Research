"""K3. Test how rows interact at fixed per-row exposure.

The zero-suffix arm is an implementable single draw. Expected rates average
two separate decisions. Edge expectations use the four combinations of
independently assigned halves. Neither combines model logits for inference.
"""
import argparse
from collections import defaultdict
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

from .config import digest
from .inc_account import table
from .inc_partition import ARMS
from .inc_label_stats import (CODES, MENU, MODELS, NONE, ROLE, TESTS, binary_filter, get_weights, graph,
                              load, signed_pair)
from .inc_stats import bootstrap
from .runlog import write_json


POLICIES = {"SS":("SS",),**{a:(a,) for a in ARMS},**{
    a:(a+"0",a+"1") for a in ("near","far","hash")}}
COMPARISONS = [(a,b) for a in ("near","far","hash") for b in ("core","top","SS")]
COMPARISONS += [("near","hash"),("near","far"),("far","hash"),("core","top"),("core","SS")]
COMPARISONS += [(a+"0",b) for a in ("near","far","hash") for b in ("core","top","SS")]
COMPARISONS += [("near0","hash0"),("near0","far0"),("far0","hash0")]
FLAGS = ("correct","rank1","concrete","invalid","bf16_tie","library_changed","forced_tie","lib_correct")
FIELD = FLAGS+("gate","margin","gap")


def dataset(root):
    data,items,by,hashes = load(root)
    raw = root/"summary/group-read/cases.csv"
    audit = raw.with_name("audit.json")
    hashes.update({str(p):digest(p) for p in (audit,raw)})
    assert json.loads(audit.read_bytes())["sha"]["cases.csv"]==hashes[str(raw)]
    graph_data = graph(items,by,binary_filter(root,hashes))
    extra = set()
    with raw.open() as f:
        for z in csv.DictReader(f):
            m,a,q,i,s = (z[k] for k in ("model","arm","menu","pair_id","role"))
            endpoint = data[m,"SS",q,i,s]
            assert a in ARMS and all(z[k]==endpoint[k] for k in
                 ("batch","product","camera","code","bin","question_id","truth_letter","truth","menu_pair_id"))
            assert z["truth"]==(z["code"] if s=="V" else NONE)
            assert int(z["correct"])==int(z["actual"]==z["truth"])
            assert int(z["invalid"])==int(z["actual"]=="invalid")
            p = np.array([float(z["logp_"+c]) for c in CODES])
            assert abs(np.exp(p).sum()-1)<1e-8
            j = CODES.index(z["code"])
            assert int(z["rank1"])==int(p[j]>np.delete(p,j).max())
            k = (m,a,q,i,s)
            assert k not in data
            data[k] = dict(z,p=p)
            extra.add(k)
    assert extra==set(product(MODELS,ARMS,MENU,items,ROLE)) and len(extra)==23040
    return data,items,graph_data,hashes


def one(r):
    j = CODES.index(r["code"])
    p = r["p"]
    other = np.delete(p,j)
    return np.array([int(r[k]) if k not in ("lib_correct","concrete")
                     else int(r["actual"] in CODES if k=="concrete" else r["library"]==r["truth"])
                     for k in FLAGS]+[float(r["gate"]),p[j]-other.mean(),p[j]-other.max()])


def menus(a,b,role):
    ans = (a+b)/2
    for j,k in enumerate(FLAGS):
        bad = k in ("invalid","bf16_tie","library_changed","forced_tie") or (k=="concrete" and role=="N")
        ans[:,j] = (np.maximum if bad else np.minimum)(a[:,j],b[:,j])
    return ans


def ci(d, inv, w, draws):
    # d is [images or edges, endpoints], w sums to 1 separately in each product.
    by = np.stack([np.bincount(inv,w*z) for z in d.T],axis=-1)
    est = draws@by/len(by)
    low,high = np.quantile(est[1:],(.025,.975),axis=0)
    return [dict(value=est[0,j],lo=low[j],hi=high[j],
                 up=int((by[:,j]>1e-9).sum()),down=int((by[:,j]<-1e-9).sum()),
                 gain=np.maximum(z,0).sum(),loss=np.maximum(-z,0).sum()) for j,z in enumerate(d.T)]


def per_image(data,items,model,draws,policies=POLICIES,comparisons=COMPARISONS,
              examples=("near0","near","far0","far"),baselines=("hash","hash0","core")):
    ids = sorted(items)
    prod = sorted({z["product"] for z in items.values()})
    inv = np.array([prod.index(items[i]["product"]) for i in ids])
    assert len(prod)==18 and np.array_equal(np.bincount(inv),np.full(18,20))
    w = np.ones(len(ids))/20
    main,contrast,codes,flips = [],[],[],[]
    marks = {}
    consistency = []
    for role in ROLE:
        for a in dict.fromkeys(a for opt in policies.values() for a in opt):
            for m in MENU:
                marks[role,a,m] = np.stack([one(data[model,a,m,i,role]) for i in ids])
            marks[role,a,"joint"] = menus(*(marks[role,a,m] for m in MENU),role)
    for m in (*MENU,"joint"):
        totals = {}
        for role in ROLE:
            for policy,arms in policies.items():
                key = dict(model=model,arm=policy,menu=m,role=role)
                mat = np.stack([marks[role,a,m] for a in arms])
                vals = totals[role,policy] = mat.mean(0)
                main.append(dict(**key,n=len(ids),**{
                      k:(col.sum() if k in FLAGS else col.mean()) for k,col in zip(FIELD,vals.T)}))
                if m=="joint":
                    for code in sorted(set(z["code"] for z in items.values())):
                        subset = np.array([items[i]["code"]==code for i in ids])
                        x = vals[subset]
                        codes.append(dict(**key,code=code,n=len(x),**{
                            k:(col.sum() if k in FLAGS else col.mean()) for k,col in zip(FIELD,x.T)}))
                if len(arms)==2:
                    for j,k in enumerate(FIELD):
                        a,b = mat[:, :, j]
                        consistency.append(dict(**key,metric=k,first_mean=a.mean(),second_mean=b.mean(),
                                                lower_half_mean=min(a.mean(),b.mean()),
                                                mean_diff=np.abs(a-b).mean(),common_mean=np.minimum(a,b).mean()))
        for arm,ref in comparisons:
            key = dict(model=model,arm=arm,reference=ref,menu=m)
            diffs = {role:totals[role,arm]-totals[role,ref] for role in ROLE}
            diffs["V-N"] = diffs["V"]-diffs["N"]
            for role,d in diffs.items():
                for j,(k,iv) in enumerate(zip(FIELD,ci(d,inv,w,draws))):
                    if role=="V-N" and k in FLAGS:
                        continue
                    contrast.append(dict(**key,role=role,metric=k,**iv))
                    if (m=="joint" and role in ROLE and k in ("rank1","correct","concrete") and
                            arm in examples and ref in baselines):
                        for i in np.flatnonzero(d[:,j]):
                            flips.append(dict(**key,role=role,metric=k,**items[ids[i]],
                                              change=d[i,j],before=totals[role,ref][i,j],after=totals[role,arm][i,j]))
    return dict(main=main,ci=contrast,codes=codes,changes=flips,spread=consistency)

def pair_vectors(data,model,arm0,arm1,edges):
    raw = []
    for menu in MENU:
        vals = []
        for e in edges:
            group = [data[model,a,menu,e[k],role] for role in ROLE
                     for a,k in ((arm0,"left"),(arm1,"right"))]
            z = signed_pair(np.stack([r["p"] for r in group]),e["A"],e["B"])
            z.update(both_correct=int(all(int(r["correct"]) for r in group[:2])),
                     both_rank1=int(all(int(r["rank1"]) for r in group[:2])),
                     both_concrete=int(all(r["actual"] in CODES for r in group[:2])))
            vals.append([z[k] for k in TESTS])
        raw.append(np.array(vals))
    return np.minimum(*raw)


def paired(data,edges,model,draws,policies=POLICIES,comparisons=COMPARISONS):
    prod,inv,w = get_weights(edges)
    assert len(prod)==18
    points,contrast = [],[]
    result = {}
    seen = {}
    for policy,arms in policies.items():
        cells = []
        for a,b in product(arms,arms):
            if (a,b) not in seen:
                seen[a,b] = pair_vectors(data,model,a,b,edges)
            cells.append(seen[a,b])
        value = result[policy] = np.mean(cells,axis=0)
        for k,v in zip(TESTS,value.T):
            points.append(dict(model=model,arm=policy,metric=k,hits=v.sum(),n=len(v),
                               rate=(w@v)/len(prod),combinations=len(cells)))
    for arm,ref in comparisons:
        d = result[arm]-result[ref]
        for k,iv in zip(TESTS,ci(d,inv,w,draws)):
            contrast.append(dict(model=model,arm=arm,reference=ref,metric=k,**iv))
    return dict(edges=points,edge_ci=contrast)


def stats(data,items,edges,draws):
    result = defaultdict(list)
    for model in MODELS:
        for d in (per_image(data,items,model,draws),paired(data,edges,model,draws)):
            for k,z in d.items():
                result[k].extend(z)
    return result


def main(root,out):
    assert not out.exists()
    data,items,edges,hashes = dataset(root)
    result = stats(data,items,edges,bootstrap(18,4000,42))
    out.mkdir()
    for k,z in result.items():
        if z:
            table(out/(k+".csv"),z)
    write_json(out/"audit.json",dict(code=digest(__file__),inputs=hashes,root=str(root),
           sha={p.name:digest(p) for p in out.glob("*.csv")},policies=POLICIES,
           draws=4000,seed=42,units=list(FIELD),
           note="V rank1 and V/N correct require both menus. N concrete is the union. "
                "V-N margin uses the visible code against seven alternative defects in both images. "
                "One draw is suffix 0. Non-integer counts average two separate halves or four edge pairs. "
                "Gain/loss are sums of positive/negative parts of the per-item difference."))
    print({k:len(v) for k,v in result.items()})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    main(**vars(ap.parse_args()))
