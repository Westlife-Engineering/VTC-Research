"""V6, X discovery. Paired window localization and offline source-strength diagnostics."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
import json
import math
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_response as v2
from .config import digest
from .inc_account import table
from .inc_fuse import read, require, sha
from .runlog import write_json


FIELDS = ("product", "camera", "batch", "code", "bin", "same_p")
LOC = ("hit1", "hit3", "area1", "area3")
CELLS = ("Tv", "Tn", "Pv", "Pn")
SIGNALS = ("k", "v", "kv", "k_ind", "v_ind", "kv_ind", "v_roll", "kv_roll",
           "mass_old", "mass_new", "k_l2", "v_l2")
LOCAL = ("h7", "h16", "g16", "g24")
TAPS = ("all", "8", "16", "24", "32")
ARMS = {f"{signal}.{donor}.{tap}": donor == "match" and signal in SIGNALS
        for donor, signal in product(("match", "wrong"), SIGNALS + LOCAL)
        for tap in (TAPS if signal in SIGNALS else ("all",))}
MAIN = "kv.match.all"
CONTROLS = ("g16.match.all", "v_l2.match.all", "kv.wrong.all")
MASS = "mass_old.match.all"
RELATION = ("kv_ind.match.all", "kv_roll.match.all")
JOINT = "joint."


def targets(rows):
    """Use V2 z only. Validate labels, response orientation and the full model/support crossing."""
    pairs, values = {}, {}
    for r in rows:
        if r["tap"] != "z":
            continue
        i, s, m = r["pair_id"], r["support"], r["model"]
        info = {k: r[k] for k in FIELDS}
        require(i and s in v2.SUPPORTS and m in v2.MODELS and (i,s,m) not in values
                and pairs.setdefault(i, info) == info, "V2 key")
        tv, tn, pv, pn = (float(r[k]) for k in CELLS)
        d, e = float(r["delta"]), float(r["E_D"])
        require(min(tv,tn,pv,pn) > 0 and np.isfinite([tv,tn,pv,pn,d,e]).all()
                and abs(math.log(tv/pv) - math.log(tn/pn) - d) < 1e-12, "V2 response")
        values[i,s,m] = d, e
    require(pairs and len(values) == len(pairs)*4, "V2 coverage")
    return pairs, values


def index(scores, cases):
    eligible, values = targets(cases)
    pairs, data = {}, defaultdict(dict)
    for r in scores:
        i, s = r["pair_id"], r["support"]
        info = {k: r[k] for k in FIELDS}
        ok = i in eligible
        require(i and s in v2.SUPPORTS and info["same_p"] in ("0","1")
                and pairs.setdefault(i,info) == info and r["eligible"] == str(int(ok))
                and (not ok or info == eligible[i]), "V6 pair or V2 mismatch")
        a = ".".join(r[k] for k in ("signal","donor","tap"))
        group = data[s,a]
        require(a in ARMS and i not in group, "V6 arm or duplicate")
        h1,h3,a1,a3 = loc = tuple(float(r[k]) for k in LOC)
        require(h1 in (0,1) and h1 <= h3 <= 1 and h3 in (0,1)
                and 0 <= a1 <= a3 <= 1 and a1 <= h1 and a3 <= h3, "localization")
        vals = list(loc)
        for prefix in ("","J"):
            for k in CELLS:
                val = r[prefix+k]
                if ok and (not prefix or ARMS[a]):
                    x = float(val)
                    require(math.isfinite(x) and x >= 0, "invalid dose")
                    vals.append(x)
                else:
                    require(val == "", "unexpected dose")
                    vals.append(np.nan)
        group[i] = vals
    ids = sorted(pairs)
    require(eligible.keys() <= pairs.keys() and all(data[s,a].keys() == pairs.keys()
            for s,a in product(v2.SUPPORTS, ARMS)), "V6 coverage")
    rows = {}
    for s in v2.SUPPORTS:
        y = np.array([(*values[i,s,"ad"],values[i,s,"qwen"][1]) if i in eligible
                      else (np.nan,)*3 for i in ids])
        readers = dict(zip(("ad_delta","ad_E_D","qwen_E_D"), y.T))
        arms = {}
        for a,joint in ARMS.items():
            group = data.pop((s,a))
            raw = np.array([group[i] for i in ids])
            arms[a] = dict(zip(LOC, raw.T[:4]), **strength(raw[:,4:8]))
            if joint:
                arms[JOINT+a] = strength(raw[:,8:])
        rows[s] = arms, readers
    return ids, pairs, rows


def strength(raw):
    """A zero in any cell invalidates the ratio. Single-region wins still allow zero."""
    tv,tn,pv,pn = raw.T
    ok = (raw > 0).all(axis=1)
    z = np.full((len(raw),2),np.nan)
    z[ok] = np.log(raw[ok,:2]/raw[ok,2:])
    d = z[:,0]-z[:,1]
    require(np.isfinite(d[ok]).all(), "nonfinite log-ratio")
    return dict(Zv=z[:,0], Zn=z[:,1], delta=d, W=.5+.5*np.sign(d),
                win=np.where(ok,d>0,np.nan), tie=np.where(ok,d==0,np.nan),
                T=.5+.5*np.sign(tv-tn), P=.5+.5*np.sign(pv-pn))


def divide(x,y):
    return np.divide(x,y,out=np.full_like(x,np.nan,dtype=float),where=y>0)


def pooled(g, nprod, cols):
    sums = np.zeros((nprod,cols.shape[1]))
    np.add.at(sums,g,cols)
    return sums


def correlations(g, weights, x, y):
    """Columns of x are arms on a common cohort. Return draw and product correlations."""
    nprod = weights.shape[1]
    count = np.bincount(g,minlength=nprod)
    def center(a):
        # Subtract a group anchor first to keep constant columns exactly zero.
        levels, first = np.unique(g,return_index=True)
        anchor = np.zeros((nprod,a.shape[1]))
        anchor[levels] = a[first]
        b = a-anchor[g]
        return b-pooled(g,nprod,b)[g]/count[g,None]
    x, y = center(x), center(y)
    xx, yy = pooled(g,nprod,x*x), pooled(g,nprod,y*y)
    xy = pooled(g,nprod,(x[:,:,None]*y[:,None,:]).reshape(len(g),x.shape[1]*y.shape[1]))
    def corr(xx,yy,xy):
        den = np.sqrt(xx[:,:,None]*yy[:,None,:])
        return divide(xy.reshape(den.shape),den)
    return corr(weights@xx, weights@yy, weights@xy), corr(xx, yy, xy)


def summary(draw):
    ok = np.isfinite(draw[1:])
    lo,hi = np.quantile(draw[1:][ok],[.025,.975]) if ok.any() else ("","")
    return dict(value=draw[0] if np.isfinite(draw[0]) else "", lo=lo, hi=hi, draws=int(ok.sum()))


def compare(tabs, products, groups, weights, support, subset, mask, name, vs, arms, readers):
    """Each contrast is re-centered on its intersection before taking paired differences."""
    a = arms[name]
    b = arms[vs] if vs else None
    header = dict(support=support,stratum=subset,arm=name,vs=vs)
    eligible = np.isfinite(readers["ad_delta"])
    def emit(kind, metric, draw, by_product, base, count, diff=None):
        n = int(count.sum())
        fields = dict(**header,metric=metric)
        row = dict(**fields,n=n,missing=int(base.sum())-n,products=int((count>0).sum()),**summary(draw))
        if diff is not None:
            row.update(gain=int((diff>0).sum()),loss=int((diff<0).sum()),equal=int((diff==0).sum()))
            if vs and metric in ("hit1","hit3","W"):
                left,right = a[metric][keep]>.5, b[metric][keep]>.5
                row.update(both=int((left & right).sum()),neither=int((~left & ~right).sum()),
                           arm_only=int((left & ~right).sum()),vs_only=int((~left & right).sum()))
        tabs[kind].append(row)
        if subset == "all" and name.endswith(".all") and (not vs or vs.endswith(".all")):
            for i,p in enumerate(products):
                val = by_product[i]
                tabs["product"].append(dict(**fields,product=p,n=int(count[i]),missing=int(base_count[i]-count[i]),
                                            value=val if np.isfinite(val) else ""))

    for metrics in (LOC, ("T","P"), ("Zv","Zn","delta","W","win","tie")):
        if metrics[0] not in a or (b is not None and metrics[0] not in b):
            continue
        base = mask if metrics == LOC else mask & eligible
        base_count = np.bincount(groups[base],minlength=len(products))
        x = np.column_stack([a[k] if b is None else a[k]-b[k] for k in metrics])
        keep = base & np.isfinite(x).all(axis=1)
        g = groups[keep]
        count = np.bincount(g,minlength=len(products))
        sums = pooled(g,len(products),x[keep])
        draws = divide(weights@sums,(weights@count)[:,None])
        by_product = divide(sums,count[:,None])
        for j,k in enumerate(metrics):
            emit("main", k, draws[:,j], by_product[:,j], base, count, x[keep,j])
        if "delta" in metrics:
            deltas = np.column_stack([t["delta"][keep] for t in (a,b) if t is not None])
            y = np.column_stack(list(readers.values()))[keep]
            draws, by_product = correlations(g,weights,deltas,y)
            for j,k in enumerate(readers):
                def contrast(r):
                    return r[:,0,j] if b is None else r[:,0,j]-r[:,1,j]
                emit("corr",k,contrast(draws),contrast(by_product),base,count)


def decide(tabs):
    rows = {(r["support"],r["metric"],r["vs"]):r for tab in ("main","corr") for r in tabs[tab]
            if r["arm"] == MAIN and r["stratum"] == "all"}
    for s in v2.SUPPORTS:
        def passed(k, vs="", minimum=-math.inf, lower=0.):
            r = rows[s,k,vs]
            return (not r["missing"] and r["value"] != "" and r["value"] >= minimum
                    and r["lo"] != "" and r["lo"] > lower)
        loc = all(passed("hit1",a,.02) for a in CONTROLS)
        win = passed("W",minimum=.55,lower=.5)
        assoc = passed("ad_E_D")
        better = all(passed("ad_E_D",a) for a in (*CONTROLS,MASS))
        strength_gate = win and assoc and better
        loc_specific = all(passed("hit1",a) for a in RELATION)
        w_specific = all(passed("W",a) for a in RELATION)
        assoc_specific = all(passed("ad_E_D",a) for a in RELATION)
        flags = dict(localization=loc, win=win, ad_corr=assoc, corr_gap=better, source=strength_gate,
                     localization_relation=loc and loc_specific, relation_W_gap=w_specific,
                     relation_corr_gap=assoc_specific, source_relation=strength_gate and w_specific and assoc_specific,
                     tracks_ad_delta=passed("ad_delta"))
        tabs["decision"].append(dict(support=s,**{k:int(x) for k,x in flags.items()}))
    tabs["decision"].append(dict(support="both",**{k:min(z[k] for z in tabs["decision"]) for k in flags}))


def examples(ids,pairs,s,arms,readers):
    """All pairs, including misses of the controls and sign disagreement in either direction."""
    for j,i in enumerate(ids):
        def value(x):
            return x[j] if np.isfinite(x[j]) else ""
        row = dict(pair_id=i,**pairs[i],support=s,eligible=int(np.isfinite(readers["ad_delta"][j])))
        for a in (MAIN,*CONTROLS,MASS,*RELATION,JOINT+MAIN):
            for k in ("hit1","W","delta"):
                if k in arms[a]:
                    row[a+"."+k] = value(arms[a][k])
        row.update({k:value(x) for k,x in readers.items()})
        yield row


def analyze(ids,pairs,rows,draws=v2.DRAWS):
    tabs = defaultdict(list)
    products, groups = np.unique([pairs[i]["product"] for i in ids],return_inverse=True)
    weights = v2.bootstrap(len(products),draws,v2.SEED).astype(float)
    masks = dict(all=np.ones(len(ids),bool))
    for field,name in (("bin","tiny"),("code","QS")):
        masks[name] = np.array([pairs[i][field] == name for i in ids])
    for s,(arms,readers) in rows.items():
        tabs["cases"].extend(examples(ids,pairs,s,arms,readers))
        for subset,mask in masks.items():
            if not mask.any():
                continue
            for a in arms:
                if subset != "all" and a not in (MAIN,*CONTROLS,MASS,*RELATION,JOINT+MAIN):
                    continue
                reference = JOINT+MAIN if a.startswith(JOINT) else MAIN
                contrasts = [(a,"")]
                if a != reference:
                    contrasts.append((reference,a))
                if a.startswith(JOINT):
                    contrasts.append((a,a[len(JOINT):]))
                for name,vs in contrasts:
                    compare(tabs,products,groups,weights,s,subset,mask,name,vs,arms,readers)
    decide(tabs)
    return tabs


def inputs(root,proof):
    geom = {str(root/"summary/isolate-input"/f):digest(root/"summary/isolate-input"/f)
            for f in ("audit.json","inputs.jsonl")}
    proof.update(geom)
    def checked(folder,name,stage,n):
        path = root/"summary"/folder
        audit = json.loads(read(path/"audit.json",proof))
        raw = read(path/name,proof)
        require(audit["manifest"] == v2.X_MANIFEST and audit["stage"] == stage and audit["n"] == n
                and audit["sha"][name] == sha(raw), "input audit "+folder)
        require(all(audit["inputs"][k]==h for k,h in geom.items()),"different T/P/U source")
        if folder == "response":
            require(audit["module"] == digest(v2.__file__), "V2 module")
        return csv.DictReader(raw.decode().splitlines())
    from . import inc_response_cross as cross
    endpoints = list(checked("response","cases.csv","response",351))
    ids,pairs,rows = index(checked("influence","scores.csv","influence01",360),endpoints)
    valid,_,extra = cross.index(endpoints)
    lookup = {i:j for j,i in enumerate(valid)}
    for s,(_,readers) in rows.items():
        for model,tap in product(v2.MODELS,v2.TAPS):
            values = extra[s,tap,model,"delta"]
            x = np.array([values[lookup[i]] if i in lookup else np.nan for i in ids])
            if model=="ad" and tap=="z":
                require(np.array_equal(x,readers["ad_delta"],equal_nan=True),"V2 response index")
            else:
                readers[model+"_delta_"+tap] = x
    counts = Counter(p["product"] for p in pairs.values())
    cameras = Counter((p["product"],p["camera"]) for p in pairs.values())
    require(len(ids) == 360 and len(counts) == 18 and set(counts.values()) == {20}
            and set(cameras.values()) == {4} and np.isfinite(rows["R1"][1]["ad_delta"]).sum() == 351,
            "X population")
    return ids,pairs,rows


def run(root,out):
    require(__debug__ and out == root/"summary/influence-stats" and not out.exists(),"fresh V6 output")
    proof = {}
    tabs = analyze(*inputs(root,proof))
    require(all(digest(f)==h for f,h in proof.items()), "changed V6 input")
    out.mkdir()
    for key,rows in tabs.items():
        table(out/(key+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),inputs=proof,
        stage="influence-stats",manifest=v2.X_MANIFEST,n=360,eligible=351,draws=v2.DRAWS,seed=v2.SEED,
        module=digest(__file__),modules={k:digest(Path(__file__).with_name(k+".py")) for k in
                ("inc_response","inc_response_cross","inc_cascade","inc_fuse","inc_fuse_stats","inc_account","runlog","config")},
        sha={f.name:digest(f) for f in out.glob("*.csv")},decision=tabs["decision"],
        inference="X exposed. Arm minus vs, blank vs for levels. Joint uses common U. Pair-weighted "
        "whole-product bootstrap shared across supports and contrasts. Delta=log(Tv/Pv)-log(Tn/Pn). "
        "W,T,P give half ties. Gain/loss count positive/negative changes including half ties. "
        "The W overlap columns count strict wins only. Localization on 360. "
        "Strength on V2 z 351. Any zero cell removes that ratio and blocks affected gates. Pooled "
        "correlations of delta after within-product centering on the common subset, subtracted per draw. "
        "Skip degenerate draws per metric. Source relation requires W and AD E_D correlation gaps. "
        "Neither localization nor association establishes actual answer changes."))
    print(out,tabs["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    run(**vars(parser.parse_args()))
