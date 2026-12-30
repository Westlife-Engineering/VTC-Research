"""J1 pairwise factorial effects. Factor order is selection support, then image reference."""
from __future__ import annotations

from collections import defaultdict
import csv
from statistics import mean, median

import numpy as np

from .config import YES, NO
from .inc_cross import BUDGETS, CELLS, require
from .inc_parent import auc
from .inc_score import cutoff

EDGES = {"selection_read1":("11","21"), "selection_read2":("12","22"),
         "reading_select1":("11","12"), "reading_select2":("21","22"),
         "joint":("11","22")}


def factorial(x):
    a,b,c,d = (float(x[k]) for k in ("11","12","21","22"))
    return dict(selection=((c-a)+(d-b))/2, reading=((b-a)+(d-c))/2,
                compatibility=((a-b)+(d-c))/2, joint=d-a,
                selection_read1=c-a, selection_read2=d-b, reading_select1=b-a, reading_select2=d-c)


def parent_cuts(path,pairs):
    if path is None:
        return {}
    by_arm = defaultdict(dict)
    products = {p["product"] for p in pairs}
    ids = {p["pair_id"] for p in pairs}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            b,pid = row["arm"],row["pair_id"]
            if b in BUDGETS:
                require(pid not in ids and pid not in by_arm[b], "parent duplicated or overlaps X")
                by_arm[b][pid] = row
    out = {}
    for b in BUDGETS:
        rows = list(by_arm[b].values())
        require(len(rows)==180 and products <= {r["product"] for r in rows}, "parent coverage")
        out[b] = {}
        for product in products:
            other = np.array([float(r["n"]) for r in rows if r["product"] != product])
            require(np.isfinite(other).all() and len(other)==170, "invalid parent normal sample")
            out[b][product] = {}
            for percentage in (10,5):
                t = cutoff(other,percentage/100)
                require(all(float(r["t"+str(percentage)])==t for r in rows if r["product"]==product),
                        "fixed threshold differs from parent table")
                out[b][product][percentage] = t
    return out


def make_cases(pairs,b,binary,parents):
    cases = []
    for p in pairs:
        pid = p["pair_id"]
        case = dict(pair_id=pid,product=p["product"],batch=p["batch"],arms={},choices={},overlap={})
        for c in CELLS:
            side = {}
            for role,tag in (("normal","N"),("visible","V")):
                qid = p[role]["view_id"]+"::binary"
                row = binary[b,c,qid]
                side[tag] = row
                if c=="11":
                    other = binary[b,"22",qid]
                    case["overlap"][tag] = len(set(row["cells"]).intersection(other["cells"]))
            n,v = side["N"]["m"],side["V"]["m"]
            arm = dict(n=n,v=v,D=v-n,C=(v+n)/2,win=int(v>n),tie=int(v==n))
            for tag,z in side.items():
                for reading in ("first-token","strict","period","library"):
                    pred = z[reading] if reading!="library" else {YES:"Yes",NO:"No"}.get(z["library"])
                    arm[tag+"_"+reading] = pred
                arm[tag+"_tie"] = z["tie"]
                arm[tag+"_correct"] = int(z["correct"])
            arm.update(hit=int(arm["V_first-token"]=="Yes"),fp=int(arm["N_first-token"]=="Yes"),
                       both=arm["N_correct"]*arm["V_correct"])
            case["arms"][c] = arm
        for s in ("R1","R2"):
            case["choices"][s] = {}
            for role,tag in (("normal","N"),("visible","V")):
                view = p[role]["view_id"]
                z = {}
                for k in ("type","location"):
                    r = parents.get((s,b,view+"::"+k))
                    if r is not None:
                        z[k] = int(r["correct"])
                        z[k+"_invalid"] = int(r["invalid"])
                        z[k+"_alarm"] = int(r["state"] in ("other","correct"))
                if "type" in z and "location" in z:
                    z["joint"] = z["type"]*z["location"]
                    z["all_three"] = z["joint"]*case["arms"][s[1]*2][tag+"_correct"]
                case["choices"][s][tag] = z
        cases.append(case)
    return cases


def calibrate(cases,fixed):
    """Hold out products within batch, also transport the 11 cut and optionally parent cuts."""
    cuts = {}
    for batch,product in sorted({(x["batch"],x["product"]) for x in cases}):
        train = [x for x in cases if x["batch"]==batch and x["product"]!=product]
        require(train, "need at least two products per batch for out-of-product thresholds")
        by_arm = {c:{} for c in CELLS}
        for alpha in (10,5):
            t = {c:cutoff(np.array([r["arms"][c]["n"] for r in train]),alpha/100) for c in CELLS}
            for c in CELLS:
                by_arm[c]["own"+str(alpha)] = t[c]
                by_arm[c]["fixed11_"+str(alpha)] = t["11"]
                if fixed:
                    by_arm[c]["parent_"+str(alpha)] = fixed[product][alpha]
        cuts[batch+"/"+product] = dict(train_n=len(train),thresholds=by_arm)
        for x in cases:
            if (x["batch"],x["product"]) != (batch,product):
                continue
            for c,r in x["arms"].items():
                for label,t in by_arm[c].items():
                    r["hit_"+label] = int(r["v"]>t)
                    r["fp_"+label] = int(r["n"]>t)
    return cuts


def transitions(a,b):
    require(len(a)==len(b),"different denominators")
    return dict(n=len(a),before=sum(a),after=sum(b),up=sum(y>x for x,y in zip(a,b)),
                down=sum(y<x for x,y in zip(a,b)))


def describe(x):
    return dict(mean=mean(x),median=median(x),abs_mean=mean(map(abs,x)),
                positive=sum(v>0 for v in x),negative=sum(v<0 for v in x),zero=sum(v==0 for v in x))


def choice_effects(cases):
    out = {}
    for tag in ("N","V"):
        scores = {}
        for field in ("type","type_invalid","type_alarm","location","location_invalid","location_alarm","joint","all_three"):
            data = [[z["choices"][s][tag][field] for z in cases if field in z["choices"][s][tag]]
                    for s in ("R1","R2")]
            scores[field] = transitions(*data)
        both = [z for z in cases if "joint" in z["choices"]["R1"][tag]]
        # Hold both actual choice answers fixed. Change only the binary decision.
        # The cross rows are never attributed actual type/location generations.
        for s in ("R1","R2"):
            scores["binary_with_"+s+"_choices_fixed"] = {c:sum(z["choices"][s][tag]["joint"]*
                 z["arms"][c][tag+"_correct"] for z in both) for c in CELLS}
        x,y = [scores["binary_with_"+s+"_choices_fixed"] for s in ("R1","R2")]
        f = factorial({c:(x[c]+y[c])/2 for c in CELLS})
        scores["three_correct_count_change"] = dict(selection=f["selection"],reading=f["reading"],
            compatibility=f["compatibility"],choice=((y["11"]-x["11"])+(y["22"]-x["22"]))/2,
            total=y["22"]-x["11"],n=len(both))
        out[tag] = scores
    return out


def summary(cases,detail=True):
    n = len(cases)
    properties = ["D","C","v","n","win","both","hit","fp"] + [
        k for k in cases[0]["arms"]["11"] if k.startswith(("hit_","fp_"))]
    cats = np.array([x["product"] for x in cases])
    out = dict(n=n,overlap={tag:describe([x["overlap"][tag] for x in cases]) for tag in ("N","V")},
               arms={},effects={},transitions={},choice=choice_effects(cases))
    for c in CELLS:
        rows = [x["arms"][c] for x in cases]
        v,m = (np.array([r[k] for r in rows]) for k in ("v","n"))
        result = {k:sum(r[k] for r in rows) for k in properties[4:]+["tie","N_tie","V_tie","V_correct","N_correct"]}
        result.update(D=float((v-m).mean()), C=float((v+m).mean()/2), auc=auc(v,m),
                      within_auc=mean(auc(v[cats==g],m[cats==g]) for g in sorted(set(cats))))
        for role in ("N","V"):
            for reading in ("first-token","strict","period","library"):
                vals = [r[role+"_"+reading] for r in rows]
                result[role+"_"+reading] = dict(yes=vals.count("Yes"),invalid=vals.count(None))
        out["arms"][c] = result
    for k in properties:
        fs = [factorial({c:x["arms"][c][k] for c in CELLS}) for x in cases]
        out["effects"][k] = {}
        for field in fs[0]:
            vals = [z[field] for z in fs]
            out["effects"][k][field] = describe(vals) if detail and k in ("D","C","n","v") else mean(vals)
    for k in ("auc","within_auc"):
        out["effects"][k] = factorial({c:out["arms"][c][k] for c in CELLS})
    for edge,(a,b) in EDGES.items():
        changes = {}
        for k in ["N_correct","V_correct","fp","hit","both"]:
            changes[k] = transitions(*[[r["arms"][c][k] for r in cases] for c in (a,b)])
        for role in ("N","V"):
            key = role+"_first-token"
            changes[role+"_changed"] = sum(z["arms"][a][key]!=z["arms"][b][key] for z in cases)
        out["transitions"][edge] = changes
    return out


def stratified(cases):
    groups = defaultdict(list)
    for row in cases:
        for key in (row["batch"],row["product"],row["batch"]+"/"+row["product"]):
            groups[key].append(row)
    result = {"all":summary(cases)}
    result.update({key:summary(part,detail="/" not in key and key.startswith("expand_"))
                   for key,part in sorted(groups.items())})
    return result


def clusters(cases):
    """Cluster bootstrap by product, retaining both batches. Thresholds are held fixed."""
    groups = defaultdict(list)
    for z in cases:
        groups[z["product"]].append(z)
    products = sorted(groups)
    rng = np.random.default_rng(942)
    idx = rng.integers(len(products),size=(5000,len(products)))
    metrics = ["D","C","win","hit","fp"]+[k for k in cases[0]["arms"]["11"] if k.startswith(("fp_","hit_"))]
    out = {}
    for key in metrics:
        values = np.array([[mean(z["arms"][c][key] for z in groups[p]) for c in CELLS] for p in products])
        fs = [factorial(dict(zip(CELLS,row))) for row in values]
        out[key] = {}
        for field in ("selection","reading","compatibility","joint"):
            y = np.array([z[field] for z in fs])
            out[key][field] = dict(macro=float(y.mean()),positive_products=int((y>0).sum()),
                                  ci95=np.quantile(y[idx].mean(1),[.025,.975]).tolist())
    return out
