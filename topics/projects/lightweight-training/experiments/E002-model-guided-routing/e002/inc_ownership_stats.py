"""L9. Direction, identical-image response and independent first-image donors.

Only the forward inputs meet the deployment contract. All other values are
prompt-preserving interventions. No target labels are assigned to those pairs.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from .config import digest
from .inc_account import table
from .inc_camera_stats import thresholds
from .inc_fuse import require
from .inc_stats import bootstrap, weighted
from .runlog import write_json

SEED, DRAWS = 42, 4000
CELLS = "AV AN BV BN VA NA VB NB VV NN VN NV DV DN EV EN".split()
ROUTES = {"paired": "ad", "ad": "ad", "full": "qwen", "global": "qwen", "all28": "qwen"}
FLAGS = "yes invalid strict strict_invalid period period_invalid library library_invalid tie changed_tie".split()
DIRS = {"R1": "A", "R2": "B"}


def effects(x, first):
    f = x[first+"V"]-x[first+"N"]
    b = x["V"+first]-x["N"+first]
    u, v = x["DV"]-x["EV"], x["DN"]-x["EN"]
    return dict(F=f, B=b, F_minus_B=f-b, B_minus_halfF=b-.5*f, B_minus_fifthF=b-.2*f,
                repeated=x["VV"]-x["NN"], normal_first=x["NV"]-x["VN"],
                donor_V=u, donor_N=v, donor_interaction=u-v, second_on_V=x["DV"]-x["DN"],
                second_on_N=x["EV"]-x["EN"], normal_order=x["N"+first]-x[first+"N"],
                reverse_vs_correct=x["V"+first]-x[first+"V"])


def decision(records):
    by = {(z["route"], z["support"], z["metric"], z["effect"]): z for z in records if z["subset"] == "all"}
    rows = []
    for support in DIRS:
        for route in ROUTES:
            def read(key, metric="m", field="lo"):
                return by[route, support, metric, key][field]
            rows.append(dict(route=route, support=support,
                reverse_strong=int(read("B_minus_halfF") > 0 and read("B","yes","estimate") >= .10-1.e-12),
                reverse_weak=int(read("F_minus_B") > 0 and read("B_minus_fifthF","m","hi") < 0)))
        for edge in ("paired-ad","all28-full"):
            r, y = (by[edge, support, m, k] for m,k in (("m","B_minus_halfF"),("yes","B")))
            sign = lambda z: int(z["lo"]>0) - int(z["hi"]<0)
            rows.append(dict(route=edge, support=support,
                cmp_direction=sign(r) if edge=="paired-ad" and sign(r)==sign(y) else 0 if edge=="paired-ad" else "",
                extra_short=int(y["lo"]>0 and y["estimate"]>=.05-1e-12) if edge=="all28-full" else ""))
    return rows


def load(root):
    p = root/"summary/ownership"
    meta = json.loads((p/"audit.json").read_bytes())
    source = p/"cases.csv"
    proof = {str(f):digest(f) for f in [p/"audit.json",source]}
    require(proof[str(source)] == meta["sha"][source.name], "case digest")
    data, index = {}, {}
    with source.open() as f:
        for z in csv.DictReader(f):
            pid, route, c = z["pair_id"], z["route"], z["cell"]
            key = pid, route, c
            require(key not in data and c in CELLS and z["model"] == ROUTES[route], "ownership key")
            row = {k:z[k] for k in "product camera batch bin code donor_id".split()}
            require(index.setdefault(pid,row) == row, "ownership design drift")
            data[key] = z
    counts = Counter((z["product"], z["camera"], z["batch"]) for z in index.values())
    require(len(counts)==180 and set(counts.values())=={2} and len(index)==360 and
            len(data)==len(index)*len(ROUTES)*len(CELLS), "ownership balance")
    for i,z in index.items():
        peers = sorted(j for j,t in index.items() if (z["product"],z["camera"])==(t["product"],t["camera"]))
        require(len(peers)==4 and peers[(peers.index(i)+1)%4] == z["donor_id"], "rotated donor")
    return data, index, proof


def summarize(data, index):
    ids = sorted(index)
    out = defaultdict(list)
    def field(key):
        return np.asarray([index[i][key] for i in ids])
    products, g = np.unique(field("product"),return_inverse=True)
    batches = field("batch")
    require(len(products)==18, "product count")
    weights = bootstrap(len(products),DRAWS,SEED)
    strata = {"all":np.ones(len(ids),bool),"tiny":field("bin")=="tiny",
              "QS":field("code")=="QS","other":field("code")!="QS","exclude_phone":field("product")!="phone_battery"}
    strata.update({"donor_"+k:np.array([index[index[i]["donor_id"]][fieldname]==label for i in ids])
                   for k,fieldname,label in (("QS","code","QS"),("tiny","bin","tiny"))})
    for k,mask in strata.items():
        require(mask.any(), "empty "+k)
    def report(route, s, metric, contrasts):
        for effect, x in contrasts.items():
            if route not in ROUTES and effect not in ("F","B","B_minus_halfF","F_minus_B","donor_N","donor_V"):
                continue
            for tag,keep in strata.items():
                if tag.startswith("donor_") and effect not in ("donor_V","donor_N"):
                    continue
                if tag!="all" and (metric not in ("m","yes") or effect not in ("F","B","B_minus_halfF","donor_N","donor_V")):
                    continue
                dist = weighted(x[keep],g[keep],weights)
                lo,hi = np.nanquantile(dist[1:],(.025,.975))
                out["main"].append(dict(route=route, support=s, metric=metric, effect=effect, subset=tag,
                    n=int(keep.sum()), estimate=dist[0], lo=lo, hi=hi, draws=int(np.isfinite(dist[1:]).sum()),
                    up=int((x[keep]>0).sum()), down=int((x[keep]<0).sum())))
    def subtract(x,y):
        require(x.keys()==y.keys(), "contrast names")
        return {key:x[key]-y[key] for key in x}
    results = {}
    for route, model in ROUTES.items():
        def vector(c,k):
            v = np.array([float(data[i,route,c][k]) for i in ids])
            require(np.isfinite(v).all() and (k not in FLAGS or np.isin(v,(0.,1.)).all()), "invalid value")
            return v
        values = {key:{c:vector(c,key) for c in CELLS} for key in ["m",*FLAGS]+(["g16"] if model=="qwen" else [])}
        for c in CELLS:
            out["answers"].append(dict(route=route, cell=c, n=len(ids), mean_m=values["m"][c].mean(),
                     **{k:int(values[k][c].sum()) for k in FLAGS}))
        for s, tag in DIRS.items():
            measures = {k:effects(values[k],tag) for k in ("m","yes","period","library","g16") if k in values}
            results[route,s] = measures
            for metric, contrasts in measures.items():
                report(route,s,metric,contrasts)
            for j,label in enumerate(products):
                keep = g == j
                out["product"].append(dict(route=route, support=s, product=label, n=int(keep.sum()),
                     **{m+"_"+k:val[keep].mean() for m in ("m","yes") for k,val in measures[m].items()}))
            # Frozen point thresholds are descriptive on the reversed layouts.
            cuts = thresholds(values["m"][tag+"N"],g,batches,weights[:1])
            for t in (10,5):
                cut = np.array([cuts[b,j,t][0] for b,j in zip(batches,g,strict=True)])
                for edge, left, right in (("F",tag+"V",tag+"N"),("B","V"+tag,"N"+tag),
                                          ("donor_V","DV","EV"),("donor_N","DN","EN")):
                    for k in ("m","yes","library","gate"):
                        a,b = (values[k][c] if k!="gate" else (values["m"][c]>cut).astype(float) for c in (left,right))
                        if k!="gate" and t==5:
                            continue
                        out["pairs"].append(dict(route=route,support=s,edge=edge,metric=k,target=t if k=="gate" else "",
                            left=left,right=right,n=len(a),left_avg=a.mean(),right_avg=b.mean(),
                            up=int((a>b).sum()),down=int((a<b).sum()),equal=int((a==b).sum())))
            for j,i in enumerate(ids):
                vs = (tag+"V",tag+"N","V"+tag,"N"+tag)
                out["cases"].append(dict(route=route, support=s, pair_id=i, **index[i],
                    **{k+"_"+p:values[k][c][j] for k in ("m","yes","tie") for p,c in
                       zip(("forward_V","forward_N","back_V","back_N"),vs,strict=True)}))
    for s in DIRS:
        for a,b in (("paired","ad"),("all28","full"),("global","full"),("all28","global")):
            for metric in ("m","yes","library"):
                report(a+"-"+b,s,metric,subtract(results[a,s][metric],results[b,s][metric]))
    out["decision"] = decision(out["main"])
    return out


def run(root, out):
    require(not out.exists() and out.parent==root/"summary", "new private destination")
    data, index, hashes = load(root)
    result = summarize(data, index)
    out.mkdir()
    for key,rows in result.items():
        table(out/(key+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv), inputs=hashes, module=digest(__file__),
      seed=SEED,draws=DRAWS,sha={f.name:digest(f) for f in sorted(out.glob("*.csv"))},
      convention="first slot is support. V/N original pair. D/E successor pair. A/B R1/R2. "
                 "All-X camera means equal raw means. Subsets are item means. Only donor_QS and donor_tiny use D instead of V to stratify. Only forward F is a task contrast."))
    print(out,{k:len(v) for k,v in result.items()},result["decision"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    run(a.root.resolve(strict=True),a.out.resolve())
