"""K1. How early is a difference between defect classes consistent across products?

For each model independently, use only within-product, same-camera class
differences. Compare directions across different discovery products with
the same two classes, then repeat on the corresponding normal controls.
All supervision here is post hoc, never an input to a model or a routing rule.
"""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from .config import digest
from .inc_account import table
from .inc_label_stats import CODES, MODELS, MENU, ROLE, load, graph, binary_filter
from .inc_stats import bootstrap
from .runlog import write_json


FOLDERS = ("label-grid","label-stats","semtrace")
SUBSETS = ("all","equal_bin","area_opposed","no_QS_ZW","no_QS")
VIS = ("H08","H16","H24","H32","Z")
PARTS = ("sel","ref","delta","rest","all","grid")
LAYERS = ("L07","L14","L21","L28")
ROWS = ("query","sep","stem","pred")


def design(edges, area):
    """Orient by label, never by the model's score or the order of images."""
    pairs = defaultdict(list)
    cases = []
    for e in edges:
        x,y = e["left"], e["right"]
        a,b = e["A"],e["B"]
        if a>b:
            a,b,x,y = b,a,y,x
        assert a<b and area[x]>0 and area[y]>0
        label = a+"-"+b
        ix = len(cases)
        pairs[label].append(ix)
        cases.append(dict(edge=ix,product=e["product"],camera=e["camera"],
                          labels=label,left=x,right=y,equal_bin=e["equal_bin"],
                          delta_area=area[x]-area[y]))
    records = []
    for code,idx in sorted(pairs.items()):
        for i,j in combinations(idx,2):
            first,second = cases[i],cases[j]
            p,q = sorted((first["product"],second["product"]))
            if p==q:
                continue
            records.append(dict(left=i,right=j,labels=code,p=p,q=q,all=1,
                    equal_bin=int(first["equal_bin"] and second["equal_bin"]),
                    area_opposed=int(first["delta_area"]*second["delta_area"]<0),
                    no_QS_ZW=int(code!="QS-ZW"),no_QS=int("QS" not in code)))
    return cases,records


def indices(records, subset, products, mult):
    """Equal product pair > equal available class pair > all matching edge pairs.

    A bootstrap copy of product p cannot have an edge to another copy of p.
    Propagate product multiplicities to the unchanged set of valid product pairs.
    """
    rows = [i for i,e in enumerate(records) if e[subset]]
    pc = [(records[i]["p"],records[i]["q"]) for i in rows]
    lab = [records[i]["labels"] for i in rows]
    unique = sorted(set(pc))
    freq = Counter(zip(pc,lab))
    types = Counter(p for p,c in freq)
    w = np.array([1./freq[p,c]/types[p] for p,c in zip(pc,lab)],dtype=np.float64)
    inv = np.array([unique.index(p) for p in pc])
    np.testing.assert_allclose(np.bincount(inv,w),np.ones(len(unique)))
    ij = np.array([(products.index(p),products.index(q)) for p,q in unique])
    weights = mult[:,ij[:,0]] * mult[:,ij[:,1]]
    valid = weights.sum(axis=1)>0
    assert valid[0] and valid[1:].mean()>.99
    weights = weights[valid]/weights[valid].sum(axis=1,keepdims=True)
    omit = np.array([[int(p!=i and q!=i) for p,q in unique] for i in products])
    assert (omit.sum(axis=1)>0).all()
    omit = omit/omit.sum(axis=1,keepdims=True)
    meta = dict(subset=subset,n=len(rows),n_pairs=len(unique),n_codes=len(set(lab)),
                n_products=len(set(x for p in unique for x in p)),draws=len(weights)-1)
    return np.array(rows),inv,w,weights,omit,meta,unique


def as_pairs(z,ix):
    rows,inv,w,_,_,_,unique = ix
    shape = (len(unique),)+z.shape[1:]
    y = z[rows].reshape(len(rows),-1)
    return np.array([np.bincount(inv,col*w) for col in y.T]).T.reshape(shape)


def unit_difference(x,left,right):
    """Zero differences have zero similarity, are ties in the sign test and are counted."""
    z = x[left].astype(np.float64)-x[right]
    assert z.ndim==2 and np.isfinite(z).all()
    n = np.linalg.norm(z,axis=1)
    return z/np.where(n>0,n,1)[:,None], n==0


def similarity(x, left, right, u, v):
    z,zero = unit_difference(x,left,right)
    out = np.empty(len(u),dtype=np.float64)
    for start in range(0,len(u),128):
        t = slice(start,start+128)
        out[t] = np.einsum("ij,ij->i",z[u[t]],z[v[t]])
    assert np.isfinite(out).all() and np.max(np.abs(out))<1+1e-9
    return np.stack((out,(out>0)+.5*(out==0),zero[u]|zero[v]),axis=1)


def vector_fields(tensors,data,order,model):
    """The semantic endpoint is aligned by class name, not option letter."""
    expected = {f"{h}.{z}" for h in VIS for z in PARTS}
    expected.update(f"{h}.{m}.{z}" for h in LAYERS for m in MENU for z in ROWS)
    assert expected <= tensors.keys(), (expected-tensors.keys())
    for key in sorted(expected):
        t = tensors[key]
        width = 1280 if key[0]=="H" else 3584
        assert t.shape==(720,width) and t.dtype==torch.float32 and torch.isfinite(t).all()
        yield key,t.numpy()
    for m in MENU:
        lp = np.stack([data[model,"SS",m,i,role]["p"] for i,role in order])
        assert lp.shape==(720,len(CODES))
        yield "Scores."+m+".centered",lp-lp.mean(axis=1,keepdims=True)


def load_order(reader, model, items):
    out = {}
    for z in reader:
        if z["model"]!=model:
            continue
        pid,role = z["pair_id"],z["role"]
        assert role in ROLE and all(z[k]==items[pid][k] for k in ("product","camera","code","bin","batch"))
        idx = int(z["index"])
        assert idx not in out
        out[idx] = pid,role
    assert set(out)==set(range(720)) and set(out.values())=={(i,k) for i in items for k in ROLE}
    return [out[i] for i in range(720)]

def grouped(data, trace, meta, items, cases, records, hashes):
    with (trace/"cases.csv").open() as f:
        reader = list(csv.DictReader(f))
    assert len(reader)==1440
    a,b = [np.array([e[key] for e in records]) for key in ("left","right")]
    store = defaultdict(dict)
    for model in MODELS:
        path = trace/(model+".pt")
        assert digest(path)==meta["sha"][path.name]
        hashes[str(path)]=meta["sha"][path.name]
        order = load_order(reader, model, items)
        positions = {x:i for i,x in enumerate(order)}
        ix = {role:[np.array([positions[e[key],role] for e in cases]) for key in ("left","right")]
              for role in ROLE}
        tensors = torch.load(path,weights_only=True,map_location="cpu")
        for name,t in vector_fields(tensors,data,order,model):
            store[name][model] = np.stack([similarity(t,*ix[role],a,b) for role in ROLE],axis=1)
    for name in tuple(store):
        if ".base." not in name:
            continue
        shift = name.replace(".base.",".shift.")
        avg = name.replace(".base.",".mean.")
        for model in MODELS:
            store[avg][model] = (store[name][model]+store[shift][model])/2
    return store


def contrast(x):
    """Transform paired raw statistics into [model, statistic] columns."""
    ad,qw = x[:,0],x[:,1]
    # axes for each: edge pairs, role (V,N), statistic (cos,sign,zero)
    labels, values = [],[]
    for model,z in (("ad",ad),("qwen",qw),("ad-qwen",ad-qw)):
        for name,column in (("V",z[:,0,0]),("N",z[:,1,0]),("V-N",z[:,0,0]-z[:,1,0]),
                            ("positive_V",z[:,0,1]),("positive_N",z[:,1,1]),
                            ("positive_gap",z[:,0,1]-z[:,1,1]),
                            ("zero_V",z[:,0,2]),("zero_N",z[:,1,2])):
            labels.append((model,name))
            values.append(column)
    return labels,np.stack(values,axis=1)


def contrasts():
    # These are within-model measurements, then differences of measurements.
    for layer in VIS:
        for part in ("grid","ref","rest","all","delta"):
            yield layer+".sel",layer+"."+part
    for a,b in zip(("H16","H24","H32","Z"), ("H08","H16","H24","H32")):
        yield a+".sel",b+".sel"
    for layer in LAYERS:
        for kind in ROWS:
            left = f"{layer}.mean.{kind}"
            base = "Z.sel" if layer=="L07" else f"L{int(layer[1:])-7:02d}.mean.{kind}"
            yield left,base


def summarize(samples, designs, products):
    main, points = [],[]
    measures = {}
    for key,s in samples.items():
        measures[key] = np.stack([s[m] for m in MODELS],axis=1)
    cols,values = zip(*(contrast(x) for x in measures.values()))
    assert all(c==cols[0] for c in cols)
    labels = cols[0]
    arr = np.stack(values,axis=1)
    keys = list(measures)
    choices = [(name,"") for name in keys]+list(contrasts())
    for sub,ix in designs.items():
        rows,_,_,w,omit,meta,groups = ix
        by = as_pairs(arr,ix)
        for name,ref in choices:
            raw = arr[:,keys.index(name)]
            z = by[:,keys.index(name)]
            if ref:
                raw = raw-arr[:,keys.index(ref)]
                z = z-by[:,keys.index(ref)]
            estimate = w@z
            low,high = np.quantile(estimate[1:],(.025,.975),axis=0)
            drop = omit@z
            av = raw[rows].mean(axis=0)
            for j,(model,k) in enumerate(labels):
                if ref and k not in ("V-N","positive_gap"):
                    continue
                if model=="ad-qwen" and k.startswith("zero_"):
                    continue
                main.append(dict(name=name,reference=ref,model=model,metric=k,**meta,
                   value=estimate[0,j],lo=low[j],hi=high[j],raw=av[j],
                   min_drop=drop[:,j].min(),max_drop=drop[:,j].max(),
                   drop_min_product=products[drop[:,j].argmin()],
                   drop_max_product=products[drop[:,j].argmax()]))
            if sub=="all" and not ref:
                for i,(p,q) in enumerate(groups):
                    points.append(dict(product=p,other=q,name=name,**{
                            model+"_"+k:z[i,j] for j,(model,k) in enumerate(labels)
                            if k in ("V","N","V-N","positive_gap")}))
    return main,points


def run(root,out):
    assert not out.exists()
    trace = root/"summary/semtrace"
    audit = trace/"audit.json"
    info = json.loads(audit.read_bytes())
    data,items,by,hashes = load(root)
    raw_graph = graph(items,by,binary_filter(root,hashes))
    files = [audit,trace/"cases.csv",root/"dataset/data/items.jsonl"]
    hashes.update({str(f):digest(f) for f in files})
    assert hashes[str(files[1])]==info["sha"]["cases.csv"]
    with files[2].open() as f:
        area = {x["pair_id"]:float(x["fg_fraction"]) for x in map(json.loads,f) if x["role"]=="visible"}
    assert set(area)==set(items) and all(a>0 and a<=1 for a in area.values())
    cases,records = design(raw_graph,area)
    assert len(records)==5434 and len(cases)==355
    products=sorted({x["product"] for x in cases})
    assert len(products)==18
    mult=bootstrap(len(products),4000,42)
    designs={k:indices(records,k,products,mult) for k in SUBSETS}
    assert [designs[k][5]["n"] for k in ("equal_bin","no_QS_ZW","no_QS")]==[996,2907,1569]
    assert len(designs["all"][-1])==143
    stats=grouped(data,trace,info,items,cases,records,hashes)
    main,points = summarize(stats,designs,products)
    out.mkdir()
    for name,rows in (("edges",cases),("matches",records),("main",main),("product",points)):
        table(out/(name+".csv"),rows)
    write_json(out/"audit.json",dict(code=digest(__file__),inputs=hashes,
        sha={p.name:digest(p) for p in out.glob("*.csv")},source=str(root),stages=sorted(stats),
        products=products,summary=[d[5] for d in designs.values()],draws=4000,seed=42,
        note="V-N subtracts the same match on normals. Each model stays in its own feature space. "
             "Cosine zero when a difference is zero. Positive counts ties as 0.5. "
             "mean denotes matched-menu similarity averaged across the two menus. "
             "Weight product pairs equally, then available code pairs, then instances. "
             "Resample whole products, never pair a repeated product with itself."))
    print(len(cases),len(records),len(main),len(points))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    run(**vars(parser.parse_args()))
