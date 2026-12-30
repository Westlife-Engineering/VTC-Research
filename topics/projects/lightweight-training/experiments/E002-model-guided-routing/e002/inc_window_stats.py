"""J3, per-model factorial contrasts and secondary ZW/HS discrimination.

Signs are in each metric's original units. Calibration is refitted per arm by
inc_score. Apply inc_stats to cases.csv for refitted pairwise intervals.
"""
from __future__ import annotations

import numpy as np

from . import inc_score as score
from .inc_stats import bootstrap, weighted

CONTRASTS = {
    "diagonal": {"SS":.5, "WW":.5, "SW":-.5, "WS":-.5},
    "reference_W_minus_S": {"WW":.5, "WS":.5, "SW":-.5, "SS":-.5},
    "query_W_minus_S": {"WW":.5, "SW":.5, "WS":-.5, "SS":-.5},
    "SS_minus_roll": {"SS":1, "SS-roll":-1},
    "WW_minus_roll": {"WW":1, "WW-roll":-1},
}
METRICS = ("D","C","rank","coverage","V_type","V_location","V_joint","V_binary",
           "N_binary","N_type","N_location","N_joint","type_rank1","type_E",
           "V_type_gate","location_rank1","V_triple","N_triple","V_ZW_HS","N_ZW_HS","ZW_HS_delta")


def semantic(z):
    s = {v:z["scores"][k] for k,v in z["menu"].items()}
    return s["ZW"] - s["HS"]


def contrasts(results, draws=4000):
    base = results["SS"]
    pids = sorted(base)
    labels,grp = np.unique([base[p]["product"] for p in pids],return_inverse=True)
    weights = bootstrap(len(labels),draws,42)
    records = []
    for name,coeff in CONTRASTS.items():
        for key in METRICS:
            values = np.array([sum(c*results[a][p].get(key,np.nan) for a,c in coeff.items()) for p in pids])
            if not np.isfinite(values).any():
                continue
            def push(group,x,v):
                finite = np.isfinite(v[1:])
                low,high = np.quantile(v[1:][finite],[.025,.975]) if finite.any() else (None,None)
                records.append(dict(contrast=name,metric=key,group=group,n=int(np.isfinite(x).sum()),
                    estimate=float(v[0]),lo=low,hi=high,valid_draws=int(finite.sum())))
            push("all",values,weighted(values,grp,weights))
            if key not in ("V_type","type_rank1","V_ZW_HS","N_ZW_HS","ZW_HS_delta"):
                continue
            groups = {}
            for code in ("ZW","HS","QS"):
                x = np.where([base[p]["code"]==code for p in pids],values,np.nan)
                if np.isfinite(x).any():
                    groups[code] = weighted(x,grp,weights)
                    push(code,x,groups[code])
            if "ZW" in groups and "HS" in groups:
                mask = [base[p]["code"] in ("ZW","HS") for p in pids]
                push("ZW minus HS",np.where(mask,values,np.nan),groups["ZW"]-groups["HS"])
    return records


def report(preds,pairs,items,geo):
    results,reports,products,flips = {},[],[],[]
    for a,answers in preds.items():
        row,results[a],by_product = score.metrics(a,answers,pairs,items,geo[a])
        reports.append(row)
        products.extend(by_product)
        for pid,d in results[a].items():
            for prefix,side in (("V","visible"),("N","normal")):
                if prefix+"_joint" in d:
                    d[prefix+"_triple"] = d[prefix+"_joint"]*d[prefix+"_binary"]
                q = answers.get(pairs[pid][side]["view_id"]+"::type")
                if q:
                    d[prefix+"_ZW_HS"] = semantic(q)
            if "V_ZW_HS" in d and "N_ZW_HS" in d:
                d["ZW_HS_delta"] = d["V_ZW_HS"]-d["N_ZW_HS"]
    for a,by in results.items():
        for b,other in results.items():
            if a!=b:
                flips.extend(dict(reference=a,arm=b,**r) for r in score.compare(by,other))
    return dict(main=reports,product=products,flips=flips,cases=[r for by in results.values() for r in by.values()],
                contrasts=contrasts(results))
