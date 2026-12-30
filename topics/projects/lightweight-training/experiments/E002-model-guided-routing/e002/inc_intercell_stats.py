"""O3 / K10. Paired response changes when a visual row cannot use its predecessors.

The original visible and normal labels are probes for counterfactual inputs.
All model comparisons are differences of paired event rates.
"""
import argparse
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_text_estimate as k7, inc_stats
from .config import digest
from .inc_account import table
from .inc_qs import check
from .runlog import write_json

j8 = k7.j8
PARENT = "0aa7cb5d4cac47b21c7881e81babfb35e6996000141db168a330e4280294c0f2"
STATS = "cdad18f466a92cadf8550752113e730e0be74355887f73a44524e65c0471b441"
ARMS = ("11","00","10","01","mask","value")
ANCHORS = {"11":"111","00":"000"}
# (before, after). Positive means the event is more frequent in the second arm.
SWITCHES = {"11-mask":("mask","11"), "11-10":("10","11"),
            "01-00":("00","01"), "11-value":("value","11")}
READOUTS = (*k7.READOUTS,"none")
IDENTITY = (*j8.CELL,"truth","menu_pair_id","question_id","truth_letter","donor_pair","donor_view")
RESPONSE = (*j8.READ,"letter","forced","library","gate","first_token","library_token","steps")


def effects(levels):
    d = {k:levels[b]-levels[a] for k,(a,b) in SWITCHES.items()}
    d["interaction"] = d["11-10"]-d["01-00"]
    return d


def validate(row,original):
    model,arm,m,pid,role = (row[k] for k in ("model","arm","menu","pair_id","role"))
    ref = original[model,ANCHORS.get(arm,"111"),m,pid,role]
    check(arm in ARMS and all(row[k]==ref[k] for k in IDENTITY)
          and int(row["replay"])==int(arm in ANCHORS) and row["reused"]=="0","wrong arm, source or identity")
    p = np.array([float(row["logp_"+k]) for k in j8.CODES])
    i = j8.CODES.index(row["code"])
    check(np.isfinite(p).all() and abs(np.exp(p).sum()-1)<1.e-5
          and int(row["rank1"])==int(p[i]>np.max(np.delete(p,i)))
          and int(row["correct"])==int(row["actual"]==row["truth"])
          and int(row["invalid"])==int(row["actual"]=="invalid"),"invalid response")
    if arm in ANCHORS:
        check(np.array_equal(p,ref["p"]) and all(row[k]==ref[k] for k in RESPONSE),"K7 endpoint changed")
    return (model,arm,m,pid,role),dict(row,p=p)


def load(root):
    original,items,edges,hashes,_ = k7.read(root,"text-source")
    check(hashes[str(root/"summary/text-source/audit.json")]==PARENT,"wrong K7 parent")
    def verified(folder,names):
        path = root/"summary"/folder/"audit.json"
        meta = json.loads(path.read_bytes())
        hashes[str(path)] = digest(path)
        for name in names:
            f = path.with_name(name)
            hashes[str(f)] = digest(f)
            check(hashes[str(f)]==meta["sha"][name],f"changed {f}")
        return meta
    meta = verified("intercell",("cases.csv","trace.csv"))
    check(meta["schema"]=="e002/intercell-checked-v1" and meta["k7"]==PARENT
          and meta["source"]==str(root/"dataset") and meta["arms"]==list(ARMS)
          and meta["menus"]==list(j8.MENU) and meta["endpoints"]==ANCHORS,"wrong O3 acceptance")
    verified("text-effects",("main.csv",))
    check(hashes[str(root/"summary/text-effects/audit.json")]==STATS,"wrong K7 estimates")
    data = {}
    with (root/"summary/intercell/cases.csv").open() as stream:
        for row in csv.DictReader(stream):
            key,case = validate(row,original)
            check(key not in data,"duplicate response")
            data[key] = case
    check(len(data)==meta["rows"]==17280 and len(items)==360 and len(edges)==355,"incomplete O3")
    return data,items,edges,hashes,bool(meta.get('simulation',False))


def controls(main,path):
    """Match both K7 endpoints for every shared readout, menu and subset."""
    fields = ("role","subset","menu","model","arm","metric")
    def key(r):
        return tuple(r[k] for k in fields)
    with path.open() as stream:
        old = {key(r):r for r in csv.DictReader(stream) if r["arm"] in ANCHORS.values()
               and r["subset"] in ("all","independent","no_QS")}
    n = 0
    for row in main:
        if row["arm"] not in ANCHORS or row["metric"]=="none":
            continue
        if row["role"]!="edge" and row["subset"]!="all":
            continue
        ref = old.pop(key(dict(row,arm=ANCHORS[row["arm"]])))
        check(all(int(ref[k])==row[k] for k in ("n","products","count"))
              and abs(float(ref["weighted"])-row["weighted"])<1.e-12,"changed K7 estimate")
        n += 1
    expected = 3*len(ANCHORS)*(5*len(k7.METRICS)+len(j8.ROLE)*len(k7.MENUS)*len(k7.READOUTS))
    check(n==expected and not old,"missing K7 estimates")
    return n


def compare(vectors,take,context,metrics,products,inv,weight,out):
    check(take.dtype==bool and take.ndim==1 and int(take.sum())==len(inv)==len(weight),"bad mask")
    check(len(products)==18 and np.allclose(np.bincount(inv,weight),1),"wrong product weights")
    draws = inc_stats.bootstrap(len(products),4000,42)
    vals = {m:{a:vectors[m,a][context["menu"]][take] for a in ARMS} for m in j8.MODELS}
    vals["ad-qwen"] = {a:vals["ad"][a]-vals["qwen"][a] for a in ARMS}
    for model,blocks in vals.items():
        base = dict(**context,model=model,n=len(inv),products=len(products))
        clusters = {a:k7.cluster_value(x,inv,weight,products) for a,x in blocks.items()}
        for arm,x in clusters.items():
            for j,k in enumerate(metrics):
                out["main"].append(dict(**base,arm=arm,metric=k,count=int(blocks[arm][:,j].sum()),
                                        weighted=float(x[:,j].mean())))
        for name,diff in effects(clusters).items():
            sample = draws@diff/len(products)
            lo,hi = np.quantile(sample[1:],[.025,.975],axis=0)
            for j,k in enumerate(metrics):
                row = dict(**base,contrast=name,metric=k)
                out["effects"].append(dict(**row,value=float(sample[0,j]),lo=float(lo[j]),hi=float(hi[j]),
                    positive=int((diff[:,j]>1e-12).sum()),negative=int((diff[:,j]<-1e-12).sum())))
                if context["menu"]=="joint":
                    for product,x in zip(products,diff[:,j],strict=True):
                        out["products"].append(dict(**row,product=product,value=float(x)))
                if model in j8.MODELS and name in SWITCHES and not k.endswith("minus_normal"):
                    a,b = SWITCHES[name]
                    x,y = blocks[a][:,j],blocks[b][:,j]
                    out["transitions"].append(dict(**row,before=a,after=b,original=int(x.sum()),
                        proposed=int(y.sum()),gained=int((y>x).sum()),lost=int((y<x).sum())))


def changes(vectors,units,metrics,rows,data=None,role=None):
    """Retain original IDs and both menu answers even for wrong-to-wrong switches."""
    for model in j8.MODELS:
        joint = {a:vectors[model,a]["joint"] for a in ARMS}
        for name,(a,b) in SWITCHES.items():
            for i,unit in enumerate(units):
                row = dict(model=model,contrast=name,before=a,after=b,**unit)
                if data is not None:
                    pid = unit["pair_id"]
                    row.update(role=role,question_id=data[model,a,"base",pid,role]["question_id"])
                    for m in j8.MENU:
                        x,y = (data[model,arm,m,pid,role]["actual"] for arm in (a,b))
                        row[m+"_before"],row[m+"_after"],row[m+"_changed"] = x,y,int(x!=y)
                for j,k in enumerate(metrics):
                    x,y = int(joint[a][i,j]),int(joint[b][i,j])
                    row[k+"_before"],row[k+"_after"],row[k+"_delta"] = x,y,y-x
                rows.append(row)


def images(data,ids,model,arm,role):
    values = k7.image_values(data,ids,model,arm,role)
    none = {m:np.array([data[model,arm,m,i,role]["actual"]==j8.NONE for i in ids]) for m in j8.MENU}
    none["joint"] = none["base"] & none["shift"]
    return {m:np.column_stack((v,none[m])) for m,v in values.items()}


def summarize(data,items,edges):
    out = {k:[] for k in ("main","effects","products","transitions","cases","edge_changes","image_changes")}
    vectors = {(m,a):k7.edge_values(data,edges,m,a) for m in j8.MODELS for a in ARMS}
    for (m,a),values in vectors.items():
        for edge,row in zip(edges,values["joint"],strict=True):
            out["cases"].append(dict(model=m,arm=a,**edge,**dict(zip(k7.METRICS,row,strict=True))))
    changes(vectors,edges,k7.METRICS,out["edge_changes"])
    for name in ("all","no_QS","independent"):
        take = np.asarray([name=="all" or e[name] for e in edges],dtype=bool)
        idx = j8.get_weights([e for i,e in enumerate(edges) if take[i]])
        for menu in k7.MENUS if name=="all" else ("joint",):
            compare(vectors,take,dict(role="edge",subset=name,menu=menu),k7.METRICS,*idx,out)
    ids = sorted(items)
    for role in j8.ROLE:
        vec = {(m,a):images(data,ids,m,a,role) for m in j8.MODELS for a in ARMS}
        changes(vec,[items[i] for i in ids],READOUTS,out["image_changes"],data,role)
        for name in ("all","no_QS"):
            take = np.asarray([name=="all" or items[i]["code"]!="QS" for i in ids],dtype=bool)
            products,inv = np.unique([items[k]["product"] for k,t in zip(ids,take) if t],return_inverse=True)
            weight = 1./np.bincount(inv)[inv]
            for menu in k7.MENUS if name=="all" else ("joint",):
                compare(vec,take,dict(role=role,subset=name,menu=menu),READOUTS,products,inv,weight,out)
    return out


def run(root,out):
    check(__debug__ and out.parent==root/"summary" and not out.exists(),"unsafe output or disabled assertions")
    data,items,edges,inputs,simulation = load(root)
    check(not simulation or "SIMULATION" in out.name,"mark simulation output")
    tables = summarize(data,items,edges)
    n = controls(tables["main"],root/"summary/text-effects/main.csv")
    out.mkdir(exist_ok=False)
    sha = {}
    for name,rows in tables.items():
        p = out/(name+".csv")
        table(p,rows)
        sha[p.name] = digest(p)
    write_json(out/"audit.json",dict(schema="e002/intercell-stats-v1",command=shlex.join(sys.orig_argv),
        source=str(root),simulation=simulation,inputs=inputs,sha=sha,modules={str(p):digest(p) for p in
        (__file__,k7.__file__,j8.__file__,k7.k4.__file__,inc_stats.__file__)},
        primary="all edge joint corrected_both 11-mask",controls=n,anchors=ANCHORS,
        contrasts_before_after=SWITCHES,interaction="(11-10)-(01-00)",seed=42,draws=4000,
        interpretation="After minus before. Original labels on counterfactual outputs measure response. "
            "N rank1 tests paired defect, N correct tests none. Joint requires both menus. corrected_both "
            "subtracts N before signs. flip_minus_normal subtracts the normal event after testing both "
            "directions and menus. ad-qwen compares paired event rates. independent excludes donors "
            "shared with edge endpoints. Change columns use joint events except explicit menu answers.",
        weighting="J8 product, camera, image, incident edge. Image readouts equally weighted within "
            "product. Paired whole-product percentile intervals. Exploratory discovery pool."))
    print(out,{k:len(v) for k,v in tables.items()},"K7 controls",n)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    run(args.root.resolve(),args.out.resolve())
