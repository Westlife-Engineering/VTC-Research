"""T4 summaries. Single-reference costs, paired outcomes, camera-matched random expectation."""
from __future__ import annotations

from collections import defaultdict
import csv
import json

import numpy as np

from . import inc_fuse as f
from .inc_fuse_stats import SUPPORTS

ROLES = ("V", "N")
BASE = {"exit28":"all28", "fixed28":"all28", "local28":"all28", "exit_m":"m28",
        "all28":"all28", "m28":"m28", "all20":"all20", "g16":"g16", "random":"all28"}
ARMS = tuple(BASE)
CONTRASTS = [(a,b) for a in ("fixed28","exit28") for b in ARMS if b != a] + [
    ("exit_m", "m28"), ("local28", "all28")]


def camera_mix(pairs, calls, always, geometry):
    """Random k of 2n images per product-camera, matching total calls, blind to V/N."""
    groups = defaultdict(list)
    for j,i in enumerate(sorted(pairs)):
        groups[pairs[i]["product"], pairs[i]["camera"]].append(j)
    p = np.zeros(calls.shape, dtype=float)
    for ids in groups.values():
        p[:, ids] = calls[:, ids].mean((1,2))[:, None, None]
        f.require(np.allclose(p[:, ids].sum((1,2)), calls[:, ids].sum((1,2)), atol=1e-10, rtol=0),
                  "random alternative uses a different call budget")
    return p, np.where(always == geometry, always, np.where(always, p[..., None], 1-p[..., None]))


def joint(a, b):
    """Both supports detect V, either support flags N. Random assignments are independent."""
    if a.dtype == bool and b.dtype == bool:
        c = a & b
        c[:, :, 1] = a[:, :, 1] | b[:, :, 1]
        return c
    c = a*b
    c[:, :, 1] = 1-(1-a[:, :, 1])*(1-b[:, :, 1])
    return c


def calls_by_arm(pairs, alarms, g, h):
    p, alarms["random"] = camera_mix(pairs, g, alarms["all28"], alarms["g16"])
    calls = dict(exit28=g, fixed28=g, exit_m=g, local28=h, random=p,
                 all28=np.broadcast_to(True, g.shape), all20=np.broadcast_to(True, g.shape),
                 m28=np.broadcast_to(True, g.shape), g16=np.broadcast_to(False, g.shape))
    for arm in ("exit28", "fixed28", "local28", "exit_m"):
        f.require(not np.any(alarms[arm] & ~calls[arm][...,None]), "skipped image triggered alarm")
    return calls


def strata(pairs):
    groups = defaultdict(list)
    for j,pid in enumerate(sorted(pairs)):
        row = pairs[pid]
        for k in ("product","batch","bin","code"):
            groups[k,row[k]].append(j)
        groups["qs","QS" if row["code"] == "QS" else "non-QS"].append(j)
    return groups


def count_rows(policy, s, acts, calls, groups):
    for arm in ARMS:
        sample = dict(policy=policy,support=s,arm=arm)
        for (axis, level), idx in groups.items():
            row = dict(**sample,axis=axis,level=level,n=len(idx))
            # A visible defect's size/code must never define a normal stratum.
            for i,role in enumerate(ROLES):
                if role == "N" and axis in ("bin","code","qs"):
                    continue
                if calls is not None:
                    row["calls_"+role] = float(calls[arm][0,idx,i].sum())
                for j,t in enumerate(f.TARGETS):
                    key = ("hit" if i==0 else "fp")+str(t)
                    rates = acts[arm][0,idx,i,j].astype(float)
                    baseline = acts[BASE[arm]][0,idx,i,j].astype(float)
                    row[key] = rates.sum()
                    row[key+"_added"] = (rates*(1-baseline)).sum()
                    row[key+"_dropped"] = ((1-rates)*baseline).sum()
            yield row


def paired(policy, s, acts, mult):
    den = mult.sum(1)
    rates = {}
    for a,y in acts.items():
        counts = np.einsum("dn,dnij->dij",mult,y,dtype=float)
        rates[a] = counts/den[:,None,None]
    for a,b in CONTRASTS:
        delta = rates[a]-rates[b]
        lo,hi = np.quantile(delta[1:], [.025,.975],axis=0)
        x,y = acts[a][0].astype(float), acts[b][0].astype(float)
        plus,minus = (x*(1-y)).sum(0), ((1-x)*y).sum(0)
        f.require(np.allclose(plus-minus,den[0]*delta[0]), "transition mismatch")
        for i,metric in enumerate(("hit","fp")):
            for j,t in enumerate(f.TARGETS):
                yield dict(policy=policy,support=s,arm=a,reference=b,metric=metric+str(t),n=den[0],
                           value=x[:,i,j].sum(),control=y[:,i,j].sum(),added=plus[i,j],dropped=minus[i,j],
                           contrast=delta[0,i,j],lo=lo[i,j],hi=hi[i,j],draws=len(den)-1)


def visible_intervals(policy, s, acts, mult, groups):
    """Pair each lesion stratum with its own denominator on each draw."""
    for (axis, level), ids in groups.items():
        if axis not in ("qs","bin"):
            continue
        weight = mult[:, ids]
        den = weight.sum(1)
        valid = den > 0
        for arm in ("fixed28", "exit28"):
            a = acts[arm][:,ids,0,:]
            b = acts["all28"][:,ids,0,:]
            diff = np.einsum("dn,dnj->dj",weight,a.astype(int)-b)
            rates = diff[valid]/den[valid,None]
            for j,t in enumerate(f.TARGETS):
                lo,hi = np.quantile(rates[1:,j],[.025,.975]) if len(rates)>1 else ("","")
                yield dict(policy=policy,support=s,axis=axis,level=level,arm=arm,
                           reference="all28",metric="hit"+str(t),n=den[0],value=a[0,:,j].sum(),
                           control=b[0,:,j].sum(),added=(a[0,:,j]&~b[0,:,j]).sum(),
                           dropped=(b[0,:,j]&~a[0,:,j]).sum(),contrast=rates[0,j],lo=lo,hi=hi,
                           valid_draws=len(rates)-1)


def costs(policy, s, calls, mult):
    """No timing model. Counts are conditional on item class and the observed study mixture."""
    den = mult.sum(1)
    for arm,x in calls.items():
        num = np.einsum("dn,dni->di",mult,x,dtype=float)
        for j,side in enumerate((*ROLES,"all")):
            n = den if side != "all" else den*2
            cnt = num[:,j] if side!="all" else num.sum(1)
            rate = cnt/n
            lo,hi = np.quantile(rate[1:],[.025,.975])
            rows = 20 if arm=="all20" else (0 if arm=="g16" else 28)
            yield dict(policy=policy,support=s,arm=arm,role=side,n=n[0],calls=cnt[0],
                       call_rate=rate[0],lo=lo,hi=hi,rows_per_call=rows,visual_rows=rows*cnt[0],
                       mean_visual_rows=rows*rate[0],skip=n[0]-cnt[0],tower_full_if_no_exit=n[0],
                       conditional_first16=n[0],conditional_last16=cnt[0])


def individual(policy, s, pairs, x, acts, calls):
    for j,pid in enumerate(sorted(pairs)):
        p = pairs[pid]
        for side,role in enumerate(ROLES):
            view = p[("visible","normal")[side]]["view_id"]
            context = dict(policy=policy,support=s,pair_id=pid,role=role,product=p["product"],
                           camera=p["camera"],batch=p["batch"],view_id=view,support_view=p["support"][s],
                           code=p["code"] if not side else "",bin=p["bin"] if not side else "",
                           g16=x[j,side,2],h16=x[j,side,3])
            for a in ARMS:
                # Random entries are conditional probabilities, not fictitious generated predictions.
                row = dict(**context,arm=a,call=(float if a=="random" else int)(calls[a][0,j,side]))
                for k,t in enumerate(f.TARGETS):
                    val = acts[a][0,j,side,k]
                    row["hit"+str(t)] = float(val) if a=="random" else int(val)
                    row["base"+str(t)] = int(acts[BASE[a]][0,j,side,k])
                yield row


def compare(policy, pairs, x, product, weights, streams, tables):
    mult = weights[:,product]
    groups = strata(pairs)
    total = {("all","*"):np.arange(len(pairs))}
    def extend(key, rows):
        tables.setdefault(key,[]).extend(rows)
    for i,s in enumerate((*SUPPORTS,"joint")):
        if s == "joint":
            acts = {a:joint(streams[0][0][a],streams[1][0][a]) for a in ARMS}
            calls = None  # Joint is robustness to the support choice, not a two-reference policy.
        else:
            acts, g, h = streams[i]
            calls = calls_by_arm(pairs, acts, g, h)
            extend("cost",costs(policy, s, calls, mult))
            extend("cases",individual(policy, s, pairs, x[i], acts, calls))
        extend("main",count_rows(policy,s,acts,calls,total))
        extend("strata",count_rows(policy,s,acts,calls,groups))
        extend("ci",paired(policy,s,acts,mult))
        extend("visible_ci",visible_intervals(policy,s,acts,mult,groups))
    # Include every error even if both policies made the same mistake.
    errors = []
    for r in tables["cases"]:
        if r["policy"] != policy or r["arm"] == "random":
            continue
        for t in f.TARGETS:
            val,old = r["hit"+str(t)],r["base"+str(t)]
            if val != int(r["role"]=="V") or val != old:
                event = ("miss" if r["role"]=="V" else "fp") if val != int(r["role"]=="V") else "corrected"
                errors.append(dict(**r,target=t,event=event,change=val-old))
    extend("errors",errors)


def write_summary(out, tables, audit):
    audit.update(arms=ARMS,case_baselines=BASE,primary="frozen/fixed28/10",
        methods={"exit28":"g16 gate then m+g16 on 28, cut refit", "fixed28":"same gate, original cut",
                 "exit_m":"same gate, raw m cut refit", "local28":"h16 gate then m+g16 on 28, cut refit",
                 "all28":"always m+g16 on 28", "all20":"always m+g16 on 20", "m28":"always m on 28",
                 "g16":"g16 only", "random":"product-camera matched number of calls to all28, else g16"},
        costs="Score replay counts per query. All primary rows charge full dual vision towers and g16 work. "
              "Each decoder call also consumes the binary prompt and output. No semantic followup included. "
              "Conditional first/last16 are hypothetical per-image counts without support caching. A cold "
              "support incurs the same tower counts as the query. Geometry-only needs no decoder. Random "
              "numbers are expectations at the same total calls per product-camera and support.",
        interpretation="Cases hit10/hit5 indicate alarm for V and N. Main/strata fp counts alarms for N. "
                       "Joint uses both V and either N, a robustness diagnostic only. Random is an offline "
                       "expectation, independently randomized by support. No V/N or truth-based assignment. "
                       "Match counts over all batches. No joint cost or invented random case labels.",
        ci="Paired whole product resampling, percentile 95%, fractions. Hold frozen X constant, refit batch "
           "including median and thresholds excluding all replicas of held product. Match random rates per "
           "draw. Uncertainty excludes the extra variance of sampling one random assignment.",
        sha={},records={})
    out.mkdir(exist_ok=False)
    for name,rows in tables.items():
        path = out/(name+".csv")
        with path.open("x",newline="") as handle:
            writer = csv.DictWriter(handle,list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        audit["sha"][path.name] = f.sha(path.read_bytes())
        audit["records"][path.name] = len(rows)
    (out/"audit.json").write_text(json.dumps(audit,allow_nan=False,indent=2)+"\n")
