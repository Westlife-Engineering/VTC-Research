"""Frozen-X product-cluster comparisons for the T6 sensitivity analysis."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .inc_fuse import TARGETS, require, sha
from .inc_fuse_stats import SUPPORTS, bootstrap

METRICS = ("hit", "fp", "located", "type_correct", "joint", "n_type_wrong", "n_position")
NORMAL = ("fp", "n_type_wrong", "n_position")
COST = ("V_binary", "N_binary", "V_type", "N_type", "V_visual", "N_visual",
        "V_blocks", "N_blocks", "V_no_type")


def paired(a, b, product, weights):
    """Compare per-pair events or amounts with fixed missingness and a changing denominator."""
    ok = np.isfinite(a)
    require(np.array_equal(ok, np.isfinite(b)) and ok.any(), "mismatched or empty eligibility")
    n = np.bincount(product[ok], minlength=weights.shape[1])
    delta = a[ok] - b[ok]
    group = np.bincount(product[ok], weights=delta, minlength=len(n))
    den = weights @ n
    valid = den > 0
    dist = (weights @ group)[valid]/den[valid]
    require(den[0] == ok.sum() and len(dist) > 1, "invalid resampling denominator")
    lo, hi = np.quantile(dist[1:], [.025,.975])
    return dict(n=int(ok.sum()), value=float(a[ok].sum()), control=float(b[ok].sum()),
                gained=float(np.maximum(delta, 0).sum()), lost=float(np.maximum(-delta, 0).sum()),
                contrast=float(dist[0]), lo=float(lo), hi=float(hi), draws=len(dist)-1,
                up=int((group > 0).sum()), down=int((group < 0).sum()))


def combine(a, b, metric):
    """Binary events or probabilities with independent uniform draws by support."""
    require(np.array_equal(np.isfinite(a), np.isfinite(b)), "cross-support eligibility mismatch")
    return 1-(1-a)*(1-b) if metric in NORMAL else a*b


def vectors(rows):
    out = {k: np.asarray([z[k] for z in rows], dtype=float) for k in (*METRICS, *COST)}
    calls = (out["V_binary"]+out["N_binary"])/2
    out.update(saved_N_binary=1-out["N_binary"], saved_binary=1-calls,
               calls_per_image=calls+(out["V_type"]+out["N_type"])/2,
               rows_per_image=(out["V_visual"]+out["N_visual"])/2,
               blocks_per_image=(out["V_blocks"]+out["N_blocks"])/2)
    return out


def strata(base):
    groups = defaultdict(list)
    for i, z in enumerate(base):
        for k in ("product", "camera", "batch", "bin", "code"):
            groups[k,z[k]].append(i)
        groups["qs", "QS" if z["code"] == "QS" else "non-QS"].append(i)
    return groups


def group_rows(context, groups, x, base):
    for (axis, level), ids in groups.items():
        rec = dict(**context, axis=axis, level=level, n=len(ids))
        for metric in (*METRICS, "V_binary", "N_binary", "V_type", "N_type"):
            if metric not in x:
                continue
            if axis in ("code", "bin", "qs") and (metric in NORMAL or metric.startswith("N_")):
                continue
            a, b = x[metric][ids], base[metric][ids]
            rec[metric+"_n"] = int(np.isfinite(a).sum())
            rec[metric] = float(np.nansum(a))
            rec[metric+"_gained"] = float(np.nansum(np.maximum(0, a-b)))
            rec[metric+"_lost"] = float(np.nansum(np.maximum(0, b-a)))
        yield rec


def cost(context, x):
    totals = {k: float(x[k].sum()) for k in COST}
    n = len(x["hit"])
    binary = totals["V_binary"]+totals["N_binary"]
    return dict(**context, pairs=n, queries=2*n, **totals, binary_calls=binary,
                all_calls=binary+totals["V_type"]+totals["N_type"],
                mean_binary_rows=binary*(20 if context["arm"]=="all20" else 28)/(2*n),
                mean_total_rows=float(x["rows_per_image"].mean()),
                mean_blocks=float(x["blocks_per_image"].mean()),
                saved_binary=float(x["saved_binary"].mean()),
                saved_N_binary=float(x["saved_N_binary"].mean()))


def screen(v, product, w):
    out = []
    saves = ("saved_N_binary", "saved_binary")
    limits = dict(saved_N_binary=.30, saved_binary=.20, hit=-.02, hit_QS=-.05)
    for s in SUPPORTS:
        for a in ("guard", "fixed28"):
            for key, limit in limits.items():
                x = v[10, s, a][key]
                y = np.zeros_like(x) if key in saves else v[10, s, "all28"][key]
                report = paired(x, y, product, w)
                out.append(dict(support=s, arm=a, metric=key, **report, min_delta=limit,
                                point_meets=int(report["contrast"] >= limit),
                                interval_reaches_below=int(report["lo"] < limit)))
    active = [z for z in out if z["arm"] == "guard"]
    recovery = sum(np.nansum(v[10,s,"guard"]["hit_QS"]-v[10,s,"fixed28"]["hit_QS"])
                   for s in SUPPORTS)
    extra_fp = [int((v[10,s,"guard"]["fp"]-v[10,s,"all28"]["fp"]).sum()) for s in SUPPORTS]
    ok = all(z["point_meets"] for z in active) and recovery > 0 and max(extra_fp) <= 0
    return out, dict(point_meets=bool(ok), risk=[(z["support"],z["metric"]) for z in active
                                                 if z["interval_reaches_below"]],
                     qs_recovered_across_supports=int(recovery), extra_fp_vs_all28=extra_fp)


def summarize(data, arms, prior):
    base = data[10,"R1","all28"]
    order = ("pair_id","product","camera","batch","code","bin")
    keys = [tuple(z[k] for k in order) for z in base]
    names, product = np.unique([z["product"] for z in base], return_inverse=True)
    require(names.tolist() == prior["products"], "unexpected product order")
    weights = bootstrap(len(names), 4000, 42)
    require(sha(weights.tobytes()) == prior["weights_sha"], "bootstrap stream changed")
    groups = strata(base)
    qs = np.array([z["code"] == "QS" for z in base])
    require(0 < qs.sum() < len(base), "no QS or no non-QS")
    v = {}
    for key, rows in data.items():
        require([tuple(z[k] for k in order) for z in rows] == keys, "paired IDs changed")
        v[key] = vectors(rows)
    tables = defaultdict(list)
    for t in TARGETS:
        for s in (*SUPPORTS, "both"):
            for a in arms:
                if s == "both":
                    v[t,s,a] = {k:combine(v[t,"R1",a][k], v[t,"R2",a][k], k) for k in METRICS}
                x = v[t,s,a]
                x["hit_QS"] = np.where(qs, x["hit"], np.nan)
                x["hit_nonQS"] = np.where(~qs, x["hit"], np.nan)
                ctx = dict(target=t, support=s, arm=a)
                if s != "both":
                    tables["cost"].append(cost(ctx, x))
                record = ctx.copy()
                for metric in (*METRICS, "hit_QS", "hit_nonQS"):
                    val = x[metric]
                    record[metric] = float(np.nansum(val))
                    record[metric+"_n"] = int(np.isfinite(val).sum())
                tables["main"].append(record)
            for a in arms:
                x = v[t,s,a]
                ctx = dict(target=t, support=s, arm=a)
                tables["strata"].extend(group_rows(ctx, groups, x, v[t,s,"all28"]))
            for arm, ref in [("guard", a) for a in arms if a != "guard"] + [("fixed28", "all28")]:
                x = v[t,s,arm]
                y = v[t,s,ref]
                for k in x:
                    report = paired(x[k], y[k], product, weights)
                    tables["ci"].append(dict(target=t,support=s,arm=arm,reference=ref,metric=k,**report))
                    if k in METRICS and ref in ("fixed28", "all28"):
                        # Keeping an additional item cannot cancel a baseline positive.
                        require(report["lost" if ref == "fixed28" else "gained"] == 0,
                                f"not nested {s} {arm} {ref} {k}")
                if arm == "guard" and ref in ("fixed28", "all28"):
                    for i,z in enumerate(base):
                        if x["hit"][i] == y["hit"][i] and x["fp"][i] == y["fp"][i]:
                            continue
                        change = {k:z[k] for k in order}
                        for k in METRICS:
                            change[k] = float(x[k][i]-y[k][i]) if np.isfinite(x[k][i]) else None
                        tables["flips"].append(dict(target=t, support=s, arm=arm, reference=ref, **change))
    tables["screen"], checks = screen(v, product, weights)
    return tables, checks
