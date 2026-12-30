"""V8. Replay exact frozen H16 taps saved during V6 and compare to its same-item controls."""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
import shlex
import sys

import numpy as np
import torch

from . import inc_codrift_op as op, inc_influence_check as check, inc_influence_stats as stats
from .config import digest
from .inc_account import table
from .inc_fuse import read,require,sha
from .runlog import write_json

w = check.w
MAIN = "s.all"
REFERENCES = ("g16.match.all","h16.match.all","kv.match.all")
BASES = ("g16.match.all","b.all","u.all","z.all")
RELATION = tuple(k+".all" for k in "lfeqw")


def cells(path,expected,proof):
    data = read(path,proof)
    require(proof[str(path)]==expected==sha(data) and len(data)==576*4*1280*2,"H16 physical tap")
    x = torch.frombuffer(bytearray(data),dtype=torch.bfloat16).reshape(576,4,1280)
    unit = op.unit(x.double().numpy())
    return unit,op.partners(unit)


def taps(root,proof):
    folder = root/"summary/influence"
    archive = json.loads(read(folder/"audit.json",proof))
    raw = read(folder/"taps.csv",proof)
    require(archive["stage"]=="influence01" and archive["manifest"]==w.X_MANIFEST and
            archive["sha"]["taps.csv"]==sha(raw),"V6 tap inventory")
    by = {}
    for z in csv.DictReader(raw.decode().splitlines()):
        v = z["view_id"]
        path = root/z["path"]
        require(path.resolve()==path and path.is_relative_to(root/"work/influence01")
                and path.name==z["sha256"]+".bf16" and archive["inputs"][str(path)]==z["sha256"]
                and v not in by,"tap ownership")
        by[v] = z
    require(len(by)==900,"unique taps")
    return by


def score_rows(values,diagnostics,head,visible):
    for k,x in values.items():
        win = np.sort(x[op.GRID],axis=1)[:,-4:].mean(1)
        yield dict(head,arm=k+".all",**{f"w{i}":v for i,v in enumerate(win)})
    top = np.argsort(-values["s"],kind="stable")[:12]
    for level,take in (("all",op.CELLS),("selected",top)):
        record = dict(head,level=level,n=len(take),**{k:float(x[take].mean()) for k,x in diagnostics.items()})
        for k,x in values.items():
            selected = np.argsort(-x,kind="stable")[:12]
            record[k+"_overlap"] = len(np.intersect1d(top,selected))
            record[k+"_mean"] = float(x[take].mean())
        require(record["s_radius"]==record["l_radius"]==record["f_radius"],"unmatched window distances")
        if visible is not None:
            record.update(touches=int((visible[take]>0).sum()),coverage=float(visible[take].sum()/visible.sum()))
        yield record


def pooled(x,y,cover,region):
    cov = cover[op.GRID].sum(1)
    top = check.target(x,cov/cov.sum())
    neg = check.target(y,cov/cov.sum())
    values = [top[k] for k in stats.LOC]
    for g in ("truth","placebo"):
        for score in (x,y):
            values.append(float(score[region[g]].mean()) if region["eligible"] else np.nan)
    return values,top,neg


def extract(root,proof,ids,pairs,by,tabs):
    sample = w.Sample(root/"dataset")
    source = {x["pair_id"]:x for x in sample.pairs}
    donors = w.views.allocation(sample)
    geometry = w.geometry.index(root)
    require(set(ids)==set(source) and set(by)==set(sample.items)|set(sample.support_rows),"population")
    entries,_ = w.b8.index(root)
    refs = w.parents(entries)
    for v,(px,z) in refs.items():
        require(by[v]["kind"]=="support" and (by[v]["pixels"],by[v]["z"])==(px,z),"support")
    @lru_cache(maxsize=16)
    def normal(v):
        return cells(root/by[v]["path"],by[v]["sha256"],proof)

    raw = defaultdict(dict)
    for i in w.order(sample):
        p = source[i]
        require(all(p[k]==pairs[i][k] for k in ("batch","product","camera")),"pair")
        cover = np.array(sample.items[p["visible"]["view_id"]]["coverage"],float).reshape(576)
        scores = {}
        for role,obj in sample.sides(p):
            v = obj["view_id"]
            z = by[v]
            query = cells(root/z["path"],z["sha256"],proof)
            for s,keys in w.SUP.items():
                old = entries["qwen",s,v]
                rid,wrong = (donors[i][k] for k in keys)
                require(rid==old["ref"] and z["kind"]=="query" and
                        (z["pixels"],z["z"])==(old["query_pixels"],old["query_sha"]),"query")
                values,diag = op.analyze(query,normal(rid),normal(wrong))
                head = dict(support=s,pair_id=i,view_id=v,product=p["product"],role=role,ref=rid,other=wrong)
                for row in score_rows(values,diag,head,cover if role=="visible" else None):
                    if "arm" in row:
                        tabs["windows"].append(row)
                        scores[s,role,row["arm"]] = np.array([row[f"w{j}"] for j in range(36)])
                    else:
                        tabs["geometry"].append(row)
        for s in w.SUP:
            for a in op.NAMES:
                k = a+".all"
                x,y = (scores[s,role,k] for role in ("visible","normal"))
                values,top,neg = pooled(x,y,cover,geometry[i,s])
                raw[s,k][i] = values
                if k==MAIN:
                    tabs["leaders"].append(dict(pair_id=i,support=s,**pairs[i],**top,
                        N_leader=neg["leader"],N_s1=neg["s1"],N_s3=neg["s3"]))
    require(len(tabs["windows"])==12960 and len(tabs["geometry"])==2880,"geometry")
    return raw


def decide(tabs):
    for s in w.SUP:
        pool = {(z["metric"],z["vs"]):z for name in ("main","corr") for z in tabs[name]
                if z["support"]==s and z["stratum"]=="all" and z["arm"]==MAIN}
        def test(k,vs="",minimum=-np.inf,lo=0.):
            z = pool[k,vs]
            return (not z["missing"] and z["value"]!="" and z["value"]>=minimum and
                    z["lo"]!="" and z["lo"]>lo)
        local = all(test("hit1",a,.02) for a in BASES)
        specific = all(test("hit1",a) for a in RELATION)
        strength = test("W",minimum=.55,lo=.5)
        related = test("ad_E_D") and all(test("ad_E_D",a) for a in BASES)
        targeted = all(test("ad_E_D",a) for a in RELATION)
        tabs["decision"].append(dict(support=s,loc=int(local),loc_specific=int(local and specific),
            W=int(strength),association=int(related),nomination=int(strength and related),
            nomination_specific=int(strength and related and targeted)))


def analyze(ids,pairs,rows,raw,tabs,draws=4000):
    products,groups = np.unique([pairs[i]["product"] for i in ids],return_inverse=True)
    weights = stats.v2.bootstrap(len(products),draws,42).astype(float)
    masks = dict(all=np.ones(len(ids),bool),tiny=np.array([pairs[i]["bin"]=="tiny" for i in ids]),
                 QS=np.array([pairs[i]["code"]=="QS" for i in ids]))
    for s,(archive,readers) in rows.items():
        arms = {a:archive[a] for a in REFERENCES}
        for name in op.NAMES:
            a = name+".all"
            data = np.array([raw[s,a][i] for i in ids])
            arms[a] = dict(zip(stats.LOC,data.T[:4]),**stats.strength(data[:,4:]))
        for subset,mask in masks.items():
            for a in arms:
                comparisons = [(a,"")] if a==MAIN else [(a,""),(MAIN,a)]
                for first,second in comparisons:
                    stats.compare(tabs,products,groups,weights,s,subset,mask,first,second,arms,readers)
        for j,i in enumerate(ids):
            cols = {a.split(".")[0]+"_"+k:v[k][j] for a,v in arms.items() for k in ("hit1","area1","delta","W")}
            cols.update({k:v[j] for k,v in readers.items()})
            tabs["cases"].append(dict(support=s,pair_id=i,**pairs[i],
                **{k:float(x) if np.isfinite(x) else "" for k,x in cols.items()}))
    decide(tabs)


def run(root,out):
    require(__debug__ and out==root/"summary/codrift" and not out.exists(),"fresh V8")
    proof = {}
    ids,pairs,rows = stats.inputs(root,proof)
    by = taps(root,proof)
    tabs = defaultdict(list)
    raw = extract(root,proof,ids,pairs,by,tabs)
    analyze(ids,pairs,rows,raw,tabs)
    require(all(digest(f)==h for f,h in proof.items()),"input drift")
    out.mkdir()
    for k,records in tabs.items():
        table(out/(k+".csv"),records)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),manifest=w.X_MANIFEST,
        stage="codrift",n=360,eligible=351,inputs=proof,module=digest(__file__),draws=4000,seed=42,
        modules={str(m.__file__):digest(m.__file__) for m in (op,stats,stats.v2,check,w,w.views,w.geometry)},
        sha={f.name:digest(f) for f in out.glob("*.csv")},
        scope="One query and matching reference for s. Only w,z need a second, wrong camera. "
              "No test-partner query or masks for any image score. All pairs except for T/P and "
              "response association. Diagnostic only, no language answers."))
    print(out,{k:len(z) for k,z in tabs.items()},tabs["decision"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    run(**vars(p.parse_args()))
