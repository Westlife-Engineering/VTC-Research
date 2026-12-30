"""N3. Compare frozen scores on the two sides of a fixed item's contrast.

'with' means contrast(V) > contrast(N), even when N is the fixed item.
An item lacking either strict side never contributes. Apply defect filters
only to V, since the original pair does not constrain the cross comparisons.
No image or date information is needed here.
"""
from collections import defaultdict
from itertools import product

import numpy as np

from .inc_stats import bootstrap

SIGNALS = ("g16", "m28", "m88", "mfull", "f28", "f88", "ffull")
DIFFS = (("f28", "ffull"), ("m28", "mfull"))
LABELS = SIGNALS + tuple(a+"-"+b for a,b in DIFFS)
METRICS = ("win_with", "win_against", "gap", "hit_with", "hit_against", "fp_with", "fp_against")
SUBSETS = ("all", "no_phone_battery", "no_qs", "tiny", "larger", "no_qs_larger")
SIDES = ("with", "against")


def _groups(cases):
    by_camera, ids, gates = defaultdict(list), set(), {}
    for r in cases:
        s, p, c = r["support"], r["product"], r["camera"]
        key = (s, r["pair_id"])
        if s not in ("R1", "R2") or key in ids:
            raise ValueError("invalid support or duplicate pair")
        ids.add(key)
        cuts = tuple(float(r["cuts"][k]) for k in SIGNALS)
        if not np.isfinite(cuts).all() or gates.setdefault((s,p), cuts) != cuts:
            raise ValueError("invalid or changing frozen cuts")
        by_camera[s,p,c].append(r)
    if not by_camera:
        raise ValueError("empty cohort")
    grouped = defaultdict(list)
    for (s,p,c), block in sorted(by_camera.items()):
        # Sorting both axes makes argmin choose the first pair_id on a tie.
        block.sort(key=lambda r:r["pair_id"])
        scores = np.asarray([[r["scores"][k] for k in (*SIGNALS, "contrast")] for r in block], float)
        if scores.shape != (len(block),len(SIGNALS)+1,2) or not np.isfinite(scores).all():
            raise ValueError("expected finite (V,N) scores")
        v, n = scores[:,:-1,0], scores[:,:-1,1]
        d = scores[:,-1,0,None] - scores[None,:,-1,1]
        win = (1. + np.sign(v[:,None,:] - n[None,:,:])) / 2.
        cuts = np.asarray(gates[s,p])
        hit, fp = v > cuts, n > cuts
        qs = np.array([r["code"] == "QS" for r in block])
        tiny = np.array([r["bin"] == "tiny" for r in block])
        if any(r["bin"] not in ("tiny","larger") for r in block):
            raise ValueError("bad size bin")
        masks = dict(all=np.ones(len(block),bool), no_phone_battery=np.full(len(block),p!="phone_battery"),
                     no_qs=~qs, tiny=tiny, larger=~tiny, no_qs_larger=~qs & ~tiny)
        grouped[s].append((p,c,masks,d,win,hit,fp))
    return grouped


def _camera(fixed, matching, eligible_v, d, win, hit, fp):
    # Axes are V,N throughout. Normalize over partners, then over fixed items.
    axis = 1 if fixed == "V" else 0
    masks = np.stack((d>0,d<0)) & eligible_v[None,:,None]
    keep = masks.any(axis=axis+1).all(axis=0)
    count = int(keep.sum())
    info = dict(pool_v=int(eligible_v.sum()), pool_n=len(d), fixed_n=count)
    if not count:
        return info, None
    masks &= np.expand_dims(keep, axis)
    weights = []
    for name, mask in zip(SIDES,masks):
        if matching == "nearest":
            nearest = np.where(mask, np.abs(d), np.inf).argmin(axis=axis)
            mask = mask & (np.arange(len(d)) == nearest[:,None] if fixed=="V"
                           else np.arange(len(d))[:,None] == nearest)
        norm = np.maximum(1,mask.sum(axis=axis,keepdims=True))
        w = mask / norm / count
        if not np.allclose(w.sum(axis=axis), keep/count, rtol=0, atol=1e-14):
            raise ValueError("wrong anchor weights")
        weights.append(w)
        uses = mask.sum(axis=1-axis)
        info["edges_"+name] = int(mask.sum())
        info["partners_"+name] = int((uses>0).sum())
        info["max_uses_"+name] = int(uses.max())
        info["max_weight_"+name] = float(w.sum(axis=1-axis).max())
        info["distance_"+name] = float((w*np.abs(d)).sum())
    partner = ((weights[0]+weights[1])/2).sum(axis=1-axis)
    info["partners"] = int((partner>0).sum())
    info["max_weight"] = float(partner.max())
    info["span"] = info["distance_with"] + info["distance_against"]
    w = np.stack(weights)
    wins = np.einsum("bij,ijs->bs",w,win)
    hits, fps = w.sum(axis=2) @ hit, w.sum(axis=1) @ fp
    values = np.stack((wins[0],wins[1],wins[0]-wins[1],hits[0],hits[1],fps[0],fps[1]))
    # Pair differences before resampling to preserve all covariance.
    diffs = [values[:,SIGNALS.index(a)]-values[:,SIGNALS.index(b)] for a,b in DIFFS]
    return info, np.column_stack([values,*diffs])


def _coverage(records):
    valid = [z for z in records if z["fixed_n"]]
    n = len(valid)
    out = dict(cameras=n, pool_cameras=len(records), products=len({z["product"] for z in valid}))
    for name in ("pool_v","pool_n","fixed_n","partners","edges_with","edges_against",
                 "partners_with","partners_against"):
        out[name] = sum(z.get(name,0) for z in records)
    if n:
        for name in ("distance_with","distance_against","span"):
            out[name] = sum(z[name] for z in valid)/n
        for name in ("max_uses_with","max_uses_against"):
            out[name] = max(z[name] for z in valid)
        for name in ("max_weight","max_weight_with","max_weight_against"):
            out[name] = max(z[name] for z in valid)/n
        out["max_fixed_weight"] = 1/(n*min(z["fixed_n"] for z in valid))
    return out


def _summarize(key, records, totals, counts, draws):
    info = _coverage(records)
    den = draws @ counts
    if not den[0]:
        return [{**key, **info, "signal":s, "draws":0} for s in LABELS]
    selected = den>0
    x = (draws[selected] @ totals.reshape(len(counts),-1)) / den[selected,None]
    x = x.reshape(-1,len(METRICS),len(LABELS))
    # Single contributing product gives point estimates only.
    have_ci = info["products"] >= 2 and len(x)>1
    if have_ci:
        lo,hi = np.quantile(x[1:],[.025,.975],axis=0)
    rows = []
    for j,name in enumerate(LABELS):
        row = dict(**key, **info, signal=name, draws=len(x)-1 if have_ci else 0)
        for i,m in enumerate(METRICS):
            row[m] = float(x[0,i,j])
            if have_ci:
                row[m+"_lo"],row[m+"_hi"] = float(lo[i,j]),float(hi[i,j])
        rows.append(row)
    return rows


def aggregate(cases):
    """One cohort per call. The caller supplies existing X-fold scores and cuts."""
    main, camera, coverage = [], [], []
    for s, groups in _groups(cases).items():
        for fixed,matching,subset in product(("V","N"),("all","nearest"),SUBSETS):
            key = dict(support=s,fixed=fixed,matching=matching,subset=subset)
            records = []
            products = sorted({p for p,c,masks,*_ in groups
                               if subset!="no_phone_battery" or p!="phone_battery"})
            index = {p:i for i,p in enumerate(products)}
            counts = np.zeros(len(index),int)
            totals = np.zeros((len(index),len(METRICS),len(LABELS)))
            for p,c,masks,*args in groups:
                if p not in index:
                    continue
                info, values = _camera(fixed,matching,masks[subset],*args)
                base = dict(**key,product=p,camera=c)
                records.append({**base,**info})
                if values is not None:
                    counts[index[p]] += 1
                    totals[index[p]] += values
                for j,label in enumerate(LABELS):
                    row = dict(**base,signal=label,fixed_n=info["fixed_n"])
                    if values is not None:
                        row.update({m:float(values[i,j]) for i,m in enumerate(METRICS)})
                    camera.append(row)
            coverage.extend(records)
            draws = bootstrap(len(index),4000,42) if len(index)>=2 else np.ones((1,len(index)),int)
            main.extend(_summarize(key,records,totals,counts,draws))
    return {"straddle-main":main, "straddle-camera":camera, "straddle-coverage":coverage}
