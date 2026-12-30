"""K6/O2. Paired K3 endpoints on order interventions with all 24 rows.

Only near0 versus hash0 and original SS enters the candidate decision.
The mechanism estimates average decisions after scoring each orientation.
A matched V also determines the N slice. No orientation is chosen by score.
"""
import argparse
from collections import defaultdict
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import inc_group_stats as g, inc_label_stats as j
from .config import digest
from .inc_account import table
from .inc_prefix_order import ARMS, SCHEMES, MENUS, MODELS, k1, require
from .inc_stats import bootstrap
from .runlog import write_json


POLICIES = {a:(a,) for a in ARMS}
POLICIES.update({s:(s+"0",s+"1") for s in SCHEMES}, raster=("SS","reverse"))
COMPARISONS = [
    ("near0","hash0"),("near0","SS"),("near0","far0"),
    ("hash0","SS"),("far0","SS"),("reverse","SS"),
    ("near1","hash1"),("near1","far1"),("near0","near1"),
    ("near","far"),("near","hash"),("far","hash"),
    ("near","raster"),("hash","raster"),("far","raster"),
    ("near","SS"),("far","SS"),("hash","SS")]


def dataset(root):
    parent,items,by,hashes = j.load(root)
    edges = j.graph(items,by,j.binary_filter(root,hashes))
    folder = root/"summary/prefix-order"
    audit = folder/"audit.json"
    raw = folder/"cases.csv"
    meta = json.loads(audit.read_bytes())
    mask = root/"summary/prefix-order-design/strata.jsonl"
    proof = mask.with_name("audit.json")
    design = json.loads(proof.read_bytes())
    require(meta["schema"]=="e002/prefix-order-checked-v1" and meta["rows"]==23040
            and meta["source"]==design["source"]==str(root/"dataset") and meta["design"]==design["design"]
            and meta["j8"]==k1.AUDIT==hashes[str(root/"summary/label-grid/audit.json")]
            and digest(raw)==meta["sha"]["cases.csv"] and digest(mask)==design["strata"],
            "wrong K6 or J8 inputs")
    hashes.update({str(p):digest(p) for p in (audit,raw,mask,proof)})
    strata = {r["pair_id"]:r for r in map(json.loads,mask.read_text().splitlines())}
    require(strata.keys()==items.keys(),"touch strata")
    data = {}
    with raw.open() as f:
        for r in csv.DictReader(f):
            m,a,q,i,s = (r[k] for k in ("model","arm","menu","pair_id","role"))
            key = m,a,q,i,s
            base = parent[m,"SS",q,i,s]
            t = strata[i]
            require(key not in data and a in ARMS and all(base[k]==r[k] for k in
                    (*j.CELL,"truth","question_id","menu_pair_id","truth_letter"))
                    and int(r["hit"])==t["n_hit"] and int(r["match_hash"])==t["hash"]
                    and int(r["match_far"])==t["far"],"duplicate K6 key or mismatched truth")
            p = np.array([float(r["logp_"+k]) for k in j.CODES])
            ix = j.CODES.index(r["code"])
            require(np.isfinite(p).all() and abs(np.exp(p).sum()-1)<1e-8
                    and int(r["rank1"])==int(p[ix]>max(np.delete(p,ix)))
                    and int(r["invalid"])==int(r["actual"]=="invalid")
                    and int(r["correct"])==int(r["truth"]==r["actual"]), "semantic scoring")
            if a=="SS":
                require(all(r[k]==base[k] for k in (*j.READ,"letter","forced","library","gate"))
                        and np.array_equal(p,base["p"]),"SS changed")
            data[key] = dict(r,p=p)
    require(data.keys()==set(product(MODELS,ARMS,MENUS,items,j.ROLE)),"K6 coverage")
    return data,items,edges,strata,hashes


def decision(main):
    records = {(z["arm"],z["role"]):z for z in main if z["model"]=="qwen" and z["menu"]=="joint"}
    result = []
    for b in ("hash0","SS"):
        for side,k in (("V","correct"),("V","rank1"),("N","correct")):
            a,r = (records[arm,side] for arm in ("near0",b))
            n = a["n"]
            require(n==r["n"]==360, "primary denominator")
            diff = int(a[k]-r[k])
            minimum = 2 if side=="V" else 0
            result.append(dict(model="qwen",menu="joint",arm="near0",reference=b,role=side,metric=k,
                after=int(a[k]),before=int(r[k]),n=n,net=diff,pp=100*diff/n,minimum_pp=minimum,
                passed=int(100*diff>=minimum*n)))
    return result


def slice_contrasts(data,items,edges,strata,model,draws):
    """For each contrast, require exact slot matches after possible reversal.

    Dual averages and four independent orientation combinations for edges
    are invariant to the alignment swap. Recompute weights within the eligible
    subset. Emit unweighted totals beside product-equal estimates.
    """
    images,paired = [],[]
    for a,b in (("near","far"),("near","hash")):
        for kind in ("matched","all_three","no_touch"):
            def keep(t):
                if kind=="no_touch":
                    return t["n_hit"]==0
                return bool(t[b] and (kind=="matched" or (t["far"] and t["hash"])))
            ids = sorted(i for i,t in strata.items() if keep(t))
            products = sorted({items[i]["product"] for i in ids})
            inv = np.array([products.index(items[i]["product"]) for i in ids])
            w = 1./np.bincount(inv)[inv]
            head = dict(model=model,arm=a,reference=b,subset=kind,menu="joint")
            def values(policy,side):
                seq = []
                for arm in POLICIES[policy]:
                    mats = [np.stack([g.one(data[model,arm,q,i,side]) for i in ids]) for q in MENUS]
                    seq.append(g.menus(*mats,side))
                return np.mean(seq,axis=0)
            for side in (*j.ROLE,"V-N"):
                if side=="V":
                    va,vb = values(a,"V"),values(b,"V")
                    left,right = va,vb
                elif side=="N":
                    na,nb = values(a,"N"),values(b,"N")
                    left,right = na,nb
                else:
                    left,right = va-na,vb-nb
                d = left-right
                for i,iv in enumerate(g.ci(d,inv,w,draws[len(products)])):
                    metric = g.FIELD[i]
                    if side=="V-N" and metric in g.FLAGS:
                        continue
                    images.append(dict(**head,role=side,metric=metric,n=len(ids),products=len(products),
                        after=float(left[:,i].mean()),before=float(right[:,i].mean()),**iv))
            if kind=="no_touch":
                # Only two edges on the two no-touch endpoints. No interval.
                continue
            valid = set(ids)
            sub = [e for e in edges if {e["left"],e["right"]}<=valid]
            prods,inv,w = j.get_weights(sub)
            def expected(policy):
                return np.mean([g.pair_vectors(data,model,u,v,sub)
                                for u,v in product(POLICIES[policy],repeat=2)],axis=0)
            left,right = expected(a),expected(b)
            for i,iv in enumerate(g.ci(left-right,inv,w,draws[len(prods)])):
                paired.append(dict(**head,metric=j.TESTS[i],n=len(sub),products=len(prods),
                    after=float(left[:,i].mean()),before=float(right[:,i].mean()),**iv))
    return dict(slice_ci=images,slice_edge_ci=paired)


def stats(data,items,edges,strata,n=4000):
    result = defaultdict(list)
    draws = {k:bootstrap(k,n,42) for k in range(2,19)}
    for model in MODELS:
        for rows in (g.per_image(data,items,model,draws[18],POLICIES,COMPARISONS,
                examples=("near0","near1","near","reverse"),baselines=("hash0","hash1","far0","far1",
                    "SS","hash","far","raster","near1")),
                g.paired(data,edges,model,draws[18],POLICIES,COMPARISONS),
                slice_contrasts(data,items,edges,strata,model,draws)):
            for key,values in rows.items():
                result[key].extend(values)
    result["decision"] = decision(result["main"])
    return result


def main(root,out):
    root,out = root.resolve(strict=True),out.resolve()
    require(not out.exists() and out.parent==root/"summary","output exists or outside summary")
    data,items,edges,strata,hashes = dataset(root)
    result = stats(data,items,edges,strata)
    out.mkdir(exist_ok=False)
    for k,z in result.items():
        if z:
            table(out/(k+".csv"),z)
    write_json(out/"audit.json",dict(schema="e002/prefix-order-stats-v1",root=str(root),
        files={m.__name__:digest(m.__file__) for m in (g,j)},code=digest(__file__),inputs=hashes,
        sha={p.name:digest(p) for p in out.glob("*.csv")},policies=POLICIES,comparisons=COMPARISONS,
        draws=4000,seed=42,units=list(g.FIELD),advance=all(x["passed"] for x in result["decision"]),
        note="Only near0 defines the candidate. Joint correct and rank1 require both menus. "
             "Dual policies average separate outcomes. J8 edges average all four orientations. "
             "Exact matching allows simultaneous reversal. Slice estimates weight eligible products equally. "
             "Slice before/after are unweighted means. Flags in main/codes are counts. "
             "N rank1 and margins refer to the paired V label. Touch slices condition on V only."))
    print({k:len(v) for k,v in result.items()},result["decision"])


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    main(**vars(ap.parse_args()))
