"""K9 paired contrasts for direct access to an image at concrete option names.

No logits are compared across models. All response indicators refer to the
original labels. A donor or a mixed input has no assigned ground truth.
"""
import argparse
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_text_estimate as k7, inc_wordswap as worker
from .config import digest
from .inc_account import table
from .inc_label_inputs import require
from .inc_stats import bootstrap
from .inc_wordswap import ARMS, ANCHORS, BITS, PARENT
from .questions import NONE
from .runlog import write_json

j8 = k7.j8
READOUTS = (*k7.READOUTS,"none")
# Ordered (before, after), always coded as after minus before.
CONTRASTS = {"only_W_minus_P":("P_only","W_only"),"drop_W_minus_P":("W_drop","P_drop"),
             "W_only":("000","W_only"),"P_only":("000","P_only"),
             "W_drop":("W_drop","111"),"P_drop":("P_drop","111"),"all":("000","111")}


def load(root,source):
    original,items,edges,hashes,baseline = k7.read(root,"text-source")
    require(hashes[str(root/"summary/text-source/audit.json")]==PARENT,"changed K7 parent")
    audit,f = source/"audit.json",source/"cases.csv"
    meta = json.loads(audit.read_bytes())
    require(meta["schema"]=="e002/wordswap-checked-v1" and meta["source"]==str(root/"dataset")
            and meta["bits"]==BITS and meta["k7"]==PARENT and meta["sha"][f.name]==digest(f),"K9 acceptance")
    hashes.update({str(audit):digest(audit),str(f):digest(f)})
    data = {}
    with f.open() as stream:
        for row in csv.DictReader(stream):
            model,arm,m,pid,role = key = tuple(row[k] for k in ("model","arm","menu","pair_id","role"))
            ref = original[model,"111",m,pid,role]
            require(key not in data and arm in ARMS and all(row[k]==ref[k] for k in
                    (*j8.CELL,"truth","menu_pair_id","question_id","truth_letter","donor_pair","donor_view")),
                    "wrong row or donor")
            scores = np.asarray([float(row["logp_"+k]) for k in j8.CODES])
            idx = j8.CODES.index(row["code"])
            require(np.isfinite(scores).all() and abs(np.exp(scores).sum()-1)<1.e-5
                    and int(row["rank1"])==int(scores[idx]>np.max(np.delete(scores,idx)))
                    and int(row["correct"])==int(row["actual"]==row["truth"])
                    and int(row["invalid"])==int(row["actual"]=="invalid"),"incorrect readout")
            if arm in ANCHORS:
                require(np.array_equal(original[key]["p"],scores) and all(row[k]==original[key][k]
                        for k in (*j8.READ,"letter","forced","library","gate","first_token","library_token","steps")),
                        "K7 readout changed")
            data[key] = dict(row,p=scores)
    require(len(data)==meta["rows"]==17280 and len(edges)==355,"incomplete K9 table")
    return data,items,edges,hashes,baseline


def images(data,ids,model,arm,role):
    values = k7.image_values(data,ids,model,arm,role)
    none = {m:np.asarray([data[model,arm,m,i,role]["actual"]==NONE for i in ids]) for m in j8.MENU}
    none["joint"] = none["base"] & none["shift"]
    return {m:np.column_stack((v,none[m])) for m,v in values.items()}


def effects(levels):
    return {name:levels[b]-levels[a] for name,(a,b) in CONTRASTS.items()}


def compare(vectors,take,context,metrics,products,inv,weight,out,baseline=None):
    """The same product draw is used for all arms, image roles and models of a subset."""
    require(take.dtype==bool and int(take.sum())==len(inv)==len(weight),"invalid observation mask")
    n = len(inv)
    draws = bootstrap(len(products),4000,42)
    vals = {m:{a:vectors[m,a][context["menu"]][take] for a in ARMS} for m in j8.MODELS}
    vals["ad-qwen"] = {a:vals["ad"][a]-vals["qwen"][a] for a in ARMS}
    for model,blocks in vals.items():
        base = dict(**context,model=model,n=n,products=len(products))
        clusters = {arm:k7.cluster_value(x,inv,weight,products) for arm,x in blocks.items()}
        for arm,x in clusters.items():
            for j,k in enumerate(metrics):
                val = dict(**base,arm=arm,metric=k,count=int(blocks[arm][:,j].sum()),weighted=float(x[:,j].mean()))
                if baseline and arm=="111" and model in j8.MODELS and k in j8.TESTS:
                    old = baseline[model,context["menu"],k]
                    require(val["count"]==int(old["count"]) and n==int(old["n"])
                            and abs(val["weighted"]-float(old["weighted"]))<1.e-12,"J8 SS mismatch")
                out["main"].append(val)
        for name,diff in effects(clusters).items():
            a,b = CONTRASTS[name]
            sample = draws@diff/len(products)
            lo,hi = np.quantile(sample[1:],[.025,.975],axis=0)
            for j,k in enumerate(metrics):
                if context["subset"]!="all" and context["role"]=="edge" and k not in k7.PRINCIPAL:
                    continue
                out["effects"].append(dict(**base,contrast=name,metric=k,value=float(sample[0,j]),
                    lo=float(lo[j]),hi=float(hi[j]),positive=int((diff[:,j]>1e-12).sum()),
                    negative=int((diff[:,j]<-1e-12).sum())))
                if context["menu"]=="joint" and context["subset"]=="all" and k in (
                        k7.TARGET,"flip_minus_normal","rank1","correct","invalid","none"):
                    for t,v in zip(products,diff[:,j],strict=True):
                        out["products"].append(dict(**base,contrast=name,metric=k,product=t,value=float(v)))
                if model not in j8.MODELS or k.endswith("minus_normal"):
                    continue
                x,y = blocks[a][:,j],blocks[b][:,j]
                out["transitions"].append(dict(**base,contrast=name,metric=k,before=a,after=b,
                    original=int(x.sum()),proposed=int(y.sum()),gained=int((y>x).sum()),lost=int((y<x).sum())))


def summarize(data,items,edges,baseline):
    out = {k:[] for k in ("main","effects","products","transitions","cases")}
    vectors = {(m,a):k7.edge_values(data,edges,m,a) for m in j8.MODELS for a in ARMS}
    for (m,a),values in vectors.items():
        for edge,row in zip(edges,values["joint"],strict=True):
            out["cases"].append(dict(model=m,arm=a,**edge,**dict(zip(k7.METRICS,row,strict=True))))
    for name in ("all","no_QS","independent","equal_bin","both_yes"):
        take = np.asarray([name=="all" or e[name] for e in edges],dtype=bool)
        idx = j8.get_weights([e for i,e in enumerate(edges) if take[i]])
        for menu in k7.MENUS if name=="all" else ("joint",):
            compare(vectors,take,dict(role="edge",subset=name,menu=menu),k7.METRICS,
                    *idx,out,baseline if name=="all" else None)
    ids = sorted(items)
    for role in j8.ROLE:
        vec = {(m,a):images(data,ids,m,a,role) for m in j8.MODELS for a in ARMS}
        for name in ("all","no_QS"):
            take = np.asarray([name=="all" or items[i]["code"]!="QS" for i in ids],dtype=bool)
            products,inv = np.unique([items[k]["product"] for k,t in zip(ids,take) if t],return_inverse=True)
            weight = 1./np.bincount(inv)[inv]
            for menu in k7.MENUS if name=="all" else ("joint",):
                compare(vec,take,dict(role=role,subset=name,menu=menu),READOUTS,products,inv,weight,out)
    return out


def run(root,out):
    require(not out.exists(),"output exists")
    data,items,edges,inputs,baseline = load(root,root/"summary/wordswap")
    tables = summarize(data,items,edges,baseline)
    out.mkdir(exist_ok=False,parents=True)
    sha = {}
    for name,rows in tables.items():
        p = out/(name+".csv")
        table(p,rows)
        sha[p.name] = digest(p)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),source=str(root),
        inputs=inputs,sha=sha,modules={str(p):digest(p) for p in
        (__file__,k7.__file__,j8.__file__,k7.k4.__file__,worker.__file__)},
        primary="all edge joint corrected_both within each model, only_W_minus_P and drop_W_minus_P",
        controls=2*3*len(j8.TESTS),seed=42,draws=4000,bits=BITS,contrasts_before_after=CONTRASTS,
        interpretation="Each contrast is after minus before. Readouts use original labels. Mixed outputs "
            "are counterfactual. N rank1 tests the paired defect, N correct tests none. Joint means both "
            "menus. corrected_both subtracts N before signs. flip_minus_normal subtracts the corresponding "
            "normal rate after requiring K4 net crossings in both directions and menus. No cross-model "
            "logit differences. independent excludes edges sharing a donor with an endpoint.",
        weighting="Edges weighted within product by J8 camera, image, incident edges. Images equally "
            "weighted per product. Paired whole-product draws. Exploratory comparisons."))
    print(out,{k:len(v) for k,v in tables.items()})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    run(args.root.resolve(),args.out.resolve())
