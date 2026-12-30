"""V9. Fixed budget at twelve, and a separate two-region comparison."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_distinct as v9
from .inc_distinct import ARMS, d, require, read, sha, table, digest, write_json

CONTROLS = ("h16","replay","shuffle","g16","g24","M7")


def inputs(root,proof):
    def checked(name,leaf):
        path = root/"summary"/name
        info = json.loads(read(path/"audit.json",proof))
        raw = read(path/leaf,proof)
        require(info["root"]==str(root) and info["manifest"]==d.X_MANIFEST and info["sha"][leaf]==sha(raw),
                "input binding")
        return info,csv.DictReader(raw.decode().splitlines())
    meta,stream = checked("distinct","cases.csv")
    require(meta["module"]==digest(v9.__file__) and meta["n"]==360 and meta["eligible"]==351,"source")
    pairs,data = {},{}
    for z in stream:
        key = i,s,role,a = tuple(z[k] for k in ("pair_id","support","role","arm"))
        require(key not in data and s in d.SUPPORTS and role in ("visible","normal") and a in ARMS,"cell key")
        h = {k:z[k] for k in ("product","camera","batch","bin","code","anchor","eligible")}
        require(pairs.setdefault(i,h)==h,"metadata")
        cells = [int(q) for q in z["cells"].split()]
        require(len(cells)==len(set(cells))==12 and min(cells)>=0 and max(cells)<576,"budget")
        valid = h["eligible"]=="1"
        require(bool(z["hits"])==bool(z["area"])==(role=="visible") and bool(z["count"])==valid
                and bool(z["win"])==(valid and a!="M7"),"available scores")
        if role=="visible":
            require(0<=float(z["area"])<=1+1.e-8 and int(z["hits"])==int(float(z["area"])>0),"coverage")
        data[key] = z
    meta,rows = checked("hidden-window","examples.csv")
    ref = {}
    for z in rows:
        i,s = z["pair_id"],z["support"]
        if z["model"]!="ad":
            continue
        require((i,s) not in ref and all(pairs[i][k]==z[k] for k in ("bin","product","camera","anchor","batch","code")),
                "C9 cohort")
        for role,t in (("visible","V"),("normal","N")):
            require(float(z["g16_"+t])==float(data[i,s,role,"g16"]["win"]),"C9 partition")
        ref[i,s] = z
    require(len(pairs)==360 and len(data)==10080 and len(ref)==702 and
            all((h["eligible"]=="1")==((i,s) in ref) for i,h in pairs.items() for s in d.SUPPORTS),"coverage")
    return pairs,data,ref,meta["n"]


def sign(x):
    return (np.sign(x)+1.)/2.


def endpoint(data,ids,eligible,s,a):
    out = {}
    for name,src in (("hit","hits"),("area","area")):
        out[name] = np.array([float(data[i,s,"visible",a][src]) for i in ids])
    for src,prefix in (("count","count_"),("win","")):
        if a=="M7" and not prefix:
            continue
        v,n = [sign(np.array([float(data[i,s,t,a][src]) for i in eligible])) for t in ("visible","normal")]
        out[prefix+"H"] = v-n
        out[prefix+"V"],out[prefix+"N"] = v,n
    return out


def decisions(rows):
    lower = {(z["support"],z["reference"],z["metric"]):z["lo"] for z in rows
             if z["arm"]=="unique" and z["subset"]=="all"}
    decision = []
    for ctrl in CONTROLS:
        gate = lambda key:int(min(lower[s,ctrl,key] for s in d.SUPPORTS)>0)
        hit = gate("hit")
        h = gate("H") if ctrl!="M7" else ""
        decision.append(dict(reference=ctrl,hit=hit,H=h,count_H=gate("count_H"),passed=int(hit and h!=0)))
    return decision


def summarize(pairs,data,ref,draws=d.DRAWS):
    ids = sorted(pairs)
    eligible = [i for i in ids if pairs[i]["eligible"]=="1"]
    products = sorted({pairs[i]["product"] for i in ids})
    weights = d.bootstrap(len(products),draws,d.SEED)
    tabs = defaultdict(list)
    def estimates(names,head,x):
        g = np.array([products.index(pairs[i]["product"]) for i in names])
        for name,keep in (("all",np.ones(len(names),bool)),
                          ("tiny",np.array([pairs[i]["bin"]=="tiny" for i in names])),
                          ("QS",np.array([pairs[i]["code"]=="QS" for i in names]))):
            sizes = np.bincount(g[keep],minlength=len(products))
            sums = np.bincount(g[keep],weights=x[keep],minlength=len(products))
            den = weights@sizes
            ok = den>0
            require(ok[0] and ok.sum()>1,"empty stratum")
            sample = (weights[ok]@sums)/den[ok]
            lo,hi = np.quantile(sample[1:],[.025,.975])
            tabs["main"].append(dict(head,subset=name,n=int(keep.sum()),products=int((sizes>0).sum()),
                                draws=len(sample)-1,value=sample[0],lo=lo,hi=hi))
            if name=="all":
                for j,p in enumerate(products):
                    if sizes[j]:
                        tabs["product"].append(dict(head,product=p,n=int(sizes[j]),value=sums[j]/sizes[j]))

    for s in d.SUPPORTS:
        raw = {a:endpoint(data,ids,eligible,s,a) for a in ARMS}
        for a,end in raw.items():
            for t in ("visible","normal"):
                rows = [data[i,s,t,a] for i in ids]
                head = dict(support=s,role=t,arm=a,n=len(ids))
                dose = {k:np.mean([float(z[k]) for z in rows]) if rows[0][k] else ""
                        for k in ("kept","active","extra","active_top","extra_top","bound")}
                tabs["geometry"].append(dict(head,changed=sum(int(z["changed"]) for z in rows),
                                              peak_error=max(float(z["error_max"]) for z in rows),**dose))
            for b in ("none",*CONTROLS) if a=="unique" else ("none",):
                for k,x in end.items():
                    if b!="none" and k not in raw[b]:
                        continue
                    diff = x if b=="none" else x-raw[b][k]
                    head = dict(support=s,arm=a,reference=b,metric=k)
                    estimates(ids if k in ("hit","area") else eligible,head,diff)
                    if b!="none" and k in ("hit","V","N","count_V"):
                        state = (6*raw[b][k]+2*x).astype(int)
                        counts = np.bincount(state,minlength=9)
                        tabs["changes"].append(dict(head,n=len(x),up=int((diff>0).sum()),down=int((diff<0).sum()),
                                               **{f"n{j//3}{j%3}":int(z) for j,z in enumerate(counts)}))
            if a!="M7":
                keep = raw["g16"]["V"]<1
                ad = np.array([float(ref[i,s]["V"]) for i in eligible])
                win = raw[a]["V"]
                tabs["overlap"].append(dict(support=s,arm=a,n=int(keep.sum()),ad=int(ad[keep].sum()),
                    selected=float(win[keep].sum()),both=int(((ad==1)&(win==1)&keep).sum()),
                    N=float(raw[a]["N"][keep].sum()),ties=int((win[keep]==.5).sum())))
        for j,i in enumerate(ids):
            x = {"hit_"+a:int(z["hit"][j]) for a,z in raw.items()}
            row = dict(pair_id=i,**pairs[i],support=s,**x)
            for a in ("unique","shuffle","h16","g16","g24","M7"):
                z = data[i,s,"visible",a]
                row.update({a+"_"+k:z[k] for k in ("cells","area","win")})
            tabs["examples"].append(row)
    tabs["decision"] = decisions(tabs["main"])
    return tabs


def save(root,out):
    require(__debug__ and out==root/"summary/distinct-stats" and not out.exists(),"fresh V9")
    proof = {}
    pairs,data,ref,n = inputs(root,proof)
    require(n==351,"C9 pairs")
    reports = summarize(pairs,data,ref)
    require(all(digest(p)==h for p,h in proof.items()),"input changed")
    out.mkdir()
    for k,z in reports.items():
        table(out/(k+".csv"),z)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),inputs=proof,
        module=digest(__file__),parent=digest(v9.__file__),manifest=d.X_MANIFEST,n=360,eligible=n,
        draws=d.DRAWS,seed=d.SEED,numpy=np.__version__,sha={p.name:digest(p) for p in out.glob("*.csv")},
        gate=all(row["passed"] for row in reports["decision"]),
        scope="V9 diagnostic on frozen discovery features. Hit and area use 360 positives. H and V,N use "
              "351 C9 regions scored by top-four window means. count_ uses selected cell counts in each region. "
              "H=V-N. switch nIJ has 0,1,2 for loss,tie,win. C9 overlap conditioned on g16 nonwins.",
        screen="Lower bounds for hit and H positive on both supports against every control. M7 lacks a "
               "continuous score so only hit is required. count_H recorded separately. No task answers."))
    print(out,{k:len(z) for k,z in reports.items()},reports["decision"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    save(**vars(parser.parse_args()))
