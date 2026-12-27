"""CPU-only paired checks for D39c. The two feasible rules can disagree in both directions."""
import csv
import numpy as np
from common import parent_file
from scorecard import table
from dose.rise_score import quota

def audit(trials,prior,union=False):
    new=("either11","replay11") if union else ("axis11","drawAxis11")
    with parent_file(prior,"all.csv").open() as f:
        old = {(r["arm"],r["id"]):r for r in csv.DictReader(f)}
    common = 0
    groups = {}
    for r in trials:
        k = r["arm"],r["id"]
        if r["arm"] not in new:
            assert all(r[x]==int(old[k][x]) for x in ("alert","called","paid","required","early","blocks"))
            assert (r["digest"] or "") == old[k]["digest"]
            assert r["cover2048"] == float(old[k]["cover2048"])
            common += 1
        groups.setdefault(r["id"],{})[r["arm"]] = r
    assert common == (6 if union else 7)*506
    rows = []
    for i,g in groups.items():
        u,h,far,axis = (g[k] for k in ("mixed","high11","far11","axis11"))
        enabled = bool(u["early"])
        base = int(u["cover2048"]>=.5)
        effect = int(h["cover2048"]>=.5)-base
        for k in set(new)|{"far11","axis11"}:
            assert g[k]["digest"] == (h if g[k]["paid"] else u)["digest"]
        if enabled:
            part = ("far" if far["paid"] else "near")+"_"+("axis" if axis["paid"] else "circle")
        else:
            part = "mandatory" if u["required"] else "early_negative"
            assert effect == 0 and u["digest"] == h["digest"]
        ms = {k:(r["forward"]+r["reverse"])/2 for k,r in g.items()}
        rows.append(dict(product=u["product"],part=part,enabled=enabled,fp=(1-u["positive"])*u["alert"],
                         tiny=u["tiny"],failed=u["tiny"]*(1-base),effect=effect,up=int(effect>0),down=int(effect<0),
                         **ms))
    records = []
    for tag in sorted(set(r["part"] for r in rows)):
        z = [r for r in rows if r["part"]==tag]
        a = {k:sum(r[k] for r in z) for k in ("fp","tiny","failed","up","down","effect")}
        records.append(dict(part=tag,items=len(z),**a,**{k:np.mean([r[k] for r in z]) for k in g}))
    table("strata.csv",records)
    act = [r for r in rows if r["enabled"]]
    observed = []
    for key,rank in (("axis11",1),("far11",0)):
        w = np.array([r["part"].split("_")[rank] in ("axis","far") for r in act])
        v = np.array([r["effect"] for r in act])
        p = np.array([r["product"] for r in act])
        expected,tail = quota(v,w,p)
        observed.append(dict(arm=key,n=len(act),k=int(w.sum()),net=int(v[w].sum()),expected=expected,ge=tail))
    if union:
        w = np.array([r["part"] != "near_circle" for r in act])
        expected,tail=quota(v,w,p)
        observed.append(dict(arm="either11",n=len(act),k=int(w.sum()),net=int(v[w].sum()),expected=expected,ge=tail))
    table("exact.csv",observed)
    return common
