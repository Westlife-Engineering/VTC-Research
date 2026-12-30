"""M10. Frozen T5 with the original (a) or shortened (c) visual MLP.

CPU only. Read the audited per-arm outcomes and medians from W/summary/offer.
No thresholds, support features, routes or answers are estimated here.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import operator
from pathlib import Path
import shlex
import sys

import numpy as np

from .config import digest
from .inc_account import table
from .inc_fuse import read, require, sha
from .inc_fuse_stats import SUPPORTS, bootstrap
from .inc_guard_band_stats import paired
from .runlog import write_json

MANIFEST = "5a7779058177611b2fd39e69795eedb853375e5b42ed38937ece6d048991ee21"
DRAWS, SEED = 4000, 42
ARMS = ("a", "c")
ROLES = ("V", "N")
META = ("product", "batch", "camera", "bin", "code")
EVENTS = ("hit", "fp", "located", "type_correct", "joint", "n_type_wrong")
DIAG = ("V_yes", "N_yes", "V_diag", "N_diag")
TIMES = ("ms", "visual_ms", "tail_ms")
COST = ("early", "alarm", "binary", "type", "tokens", "input", "visual")
LIMITS = {"hit": (">=", -.02), "hit_QS": (">=", -.05), "hit_tiny": (">=", -.05),
          "fp": ("<=", 0), "n_type_wrong": ("<=", 0)}
DUAL = {"hit": (">=", -.02), "located": (">=", -.02), "joint": (">=", -.02),
        "fp": ("<=", 0)}


def index(rows, *fields):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in fields)
        require(all(key) and key not in result and None not in row and None not in row.values(),
                f"invalid or duplicate key {key}")
        result[key] = row
    return result


def validate_case(z, requests):
    """Check invocation, answer and time denominators against one another."""
    pid = z["pair_id"]
    vals = {k: int(z[k]) if z[k] != "" else None for k in (*EVENTS, *DIAG)}
    require(all(vals[k] in (0, 1) for k in ("hit","fp","type_correct","n_type_wrong"))
            and all(v in (0, 1, None) for v in vals.values()), f"event {pid}")
    for role, event in zip(ROLES, ("hit", "fp")):
        row = requests[role]
        binary = int(z[role+"_binary"])
        alarm = vals[event]
        require(binary in (0, 1) and alarm <= binary and int(z[role+"_type"]) == alarm
                and int(z[role+"_blocks"]) == 16*(1+binary)
                and int(z[role+"_visual"]) == 28*(binary+alarm), f"call budget {pid}")
        require(all((vals[role+"_"+k] is not None) == bool(binary) for k in ("yes", "diag")),
                f"diagnostic eligibility {pid}")
        require(tuple(int(row[k]) for k in ("early", "alarm", "binary", "type", "visual"))
                == (1-binary, alarm, binary, alarm, 28*(binary+alarm)), f"timed calls {pid}")
        require(all(int(row[k]) >= 1+alarm if binary else int(row[k]) == 0
                    for k in ("tokens", "input")), f"lengths {pid}")
        require((row["tail_ms"] != "") == bool(binary) and
                all(np.isfinite(float(row[k])) and float(row[k]) > 0 for k in TIMES if row[k] != ""),
                f"time boundary {pid}")
        require(row["ms"] and row["visual_ms"] and row["view_id"] and row["gpu"], f"time fields {pid}")
    loc = vals["located"]
    require(int(z["V_no_type"]) == 0 and vals["type_correct"] == vals["hit"]*(vals["V_diag"] or 0)
            and vals["n_type_wrong"] == vals["fp"]*(1-(vals["N_diag"] or 0)), f"type outcome {pid}")
    require((loc is None and vals["joint"] is None) or
            (loc is not None and loc <= vals["hit"] and vals["joint"] == loc*vals["type_correct"]),
            f"joint outcome {pid}")


def align(cases, times):
    """Canonical pair order, then V/N within each pair. No positional CSV joins."""
    c = index(cases, "pair_id", "support", "arm")
    t = index(times, "pair_id", "support", "arm", "role")
    ids = sorted({pid for pid,_,_ in c})
    require(set(c) == {(pid,s,a) for pid in ids for s in SUPPORTS for a in ARMS}
            and set(t) == {(*k,r) for k in c for r in ROLES}, "missing arm, support or request")
    views = {}
    for pid in ids:
        base = c[pid,"R1","a"]
        require(all(base[k] for k in META), f"missing stratum {pid}")
        for s in SUPPORTS:
            a, b = c[pid,s,"a"], c[pid,s,"c"]
            for arm in ARMS:
                z = c[pid,s,arm]
                require(all(z[k] == base[k] for k in META)
                        and (z["located"] == "") == (base["located"] == ""), f"case drift {pid}")
                rows = {r:t[pid,s,arm,r] for r in ROLES}
                validate_case(z, rows)
                for r,row in rows.items():
                    require(all(row[k] == base[k] for k in META)
                            and views.setdefault((pid,r), row["view_id"]) == row["view_id"],
                            f"request drift {pid}")
                    ref = t[pid,s,"a",r]
                    require(row["gpu"] == ref["gpu"] and row["early"] == ref["early"],
                            f"changed device or early exit {pid}")
            if a["hit"] == b["hit"] == "1":
                require(a["located"] == b["located"], f"changed common vote {pid}")
    require(len(set(views.values())) == 2*len(ids), "repeated view")
    data = {(s,a): [c[i,s,a] for i in ids] for s in SUPPORTS for a in ARMS}
    samples = {(s,a): [t[i,s,a,r] for i in ids for r in ROLES] for s,a in data}
    return data, samples


def load(root, hashes):
    folder = root/"summary/offer"
    audit = json.loads(read(folder/"audit.json", hashes))
    require(audit["manifest"] == MANIFEST and audit["n"] == 1080, "not frozen W")
    def rows(name):
        raw = read(folder/name, hashes)
        require(sha(raw) == audit["sha"][name], f"changed {name}")
        return csv.DictReader(raw.decode().splitlines())
    data, samples = align(rows("cases.csv"), rows("times.csv"))
    base = data["R1","a"]
    cells = Counter((z["product"],z["batch"]) for z in base)
    require(len(base) == 1080 and len({z["product"] for z in base}) == 18
            and len({z["batch"] for z in base}) == 6 and set(cells.values()) == {10}
            and sum(z["bin"] == "tiny" for z in base) == 624
            and sum(z["code"] == "QS" for z in base) == 280
            and sum(z["located"] != "" for z in base) == 994, "W denominators")
    return data, samples


def screen(section, support, metric, report, op, limit, negative_ms=None):
    """Intervals are descriptive except where M10 explicitly requires exclusion of zero."""
    test = {">=":operator.ge, "<=":operator.le, "<":operator.lt}[op]
    ok = test(report["contrast"], limit)
    ends = [test(report[k], limit) for k in ("lo", "hi")]
    unit = "fraction" if section == "quality" or metric == "mean_ms_relative" else "ms"
    return dict(section=section, support=support, metric=metric, unit=unit, **report, operator=op, limit=limit,
                point_meets=int(ok), interval="inside" if all(ends) else "crosses" if any(ends) else "outside",
                require_negative_ci=int(negative_ms is not None), ms_hi=negative_ms,
                passed=int(ok and (negative_ms is None or negative_ms < 0)))


def vector(rows, field):
    return np.array([z[field] if z[field] != "" else np.nan for z in rows], float)


def split_groups(rows, fields):
    for field in fields:
        values = np.asarray([r[field] for r in rows])
        for value in np.unique(values):
            yield field, value, values == value


def alarm_groups(a, c, early):
    """The four alarm combinations partition all requests. Other groups overlap."""
    return dict(all=np.ones(len(a),bool), early=early, continued=~early, both_alarm=a & c,
                neither=~(a | c), a_only=a & ~c, c_only=c & ~a, continued_neither=~(a | c | early),
                continued_same=(a == c) & ~early)


def quality(data, g, weights, tables):
    base = data["R1","a"]
    groups = list(split_groups(base, META))
    v = {key:{k:vector(rows,k) for k in (*EVENTS,*DIAG)} for key,rows in data.items()}
    for arm in ARMS:
        u, w = v["R1",arm], v["R2",arm]
        dual = {k:(np.maximum if k in ("fp","n_type_wrong") else np.minimum)(u[k], w[k])
                for k in EVENTS}
        dual.update(any_hit=np.maximum(u["hit"],w["hit"]), both_fp=np.minimum(u["fp"],w["fp"]))
        v["both",arm] = dual
    for s in (*SUPPORTS, "both"):
        for arm in ARMS:
            x = v[s,arm]
            x["hit_QS"] = np.where([z["code"] == "QS" for z in base], x["hit"], np.nan)
            x["hit_tiny"] = np.where([z["bin"] == "tiny" for z in base], x["hit"], np.nan)
            summary = dict(support=s, arm=arm)
            for k,values in x.items():
                summary[k], summary[k+"_n"] = int(np.nansum(values)), int(np.isfinite(values).sum())
            tables["main"].append(summary)
        control, candidate = v[s,"a"], v[s,"c"]
        gates = DUAL if s == "both" else LIMITS
        for k,x in candidate.items():
            y = control[k]
            role = "N" if k in ("fp","n_type_wrong","both_fp","N_yes","N_diag") else "V"
            ctx = dict(support=s, role=role, metric=k, pool=len(base))
            report = paired(x, y, g, weights)
            tables["ci"].append(dict(**ctx, **report))
            if k in gates:
                tables["screen"].append(screen("quality", s, k, report, *gates[k]))
            for axis,level,mask in groups:
                if axis in ("bin","code") and (role == "N" or k.startswith("hit_")):
                    continue
                a, c = y[mask], x[mask]
                d = c-a
                tables["strata"].append(dict(**ctx, axis=axis, level=level, group_n=len(a),
                    n=int(np.isfinite(d).sum()), control=int(np.nansum(a)), value=int(np.nansum(c)),
                    gained=int((d > 0).sum()), lost=int((d < 0).sum())))
            if s != "both" and (k in DIAG or k in ("joint","type_correct","located","n_type_wrong")):
                alarm = "hit" if role == "V" else "fp"
                masks = alarm_groups(control[alarm].astype(bool), candidate[alarm].astype(bool),
                                     np.isnan(control[role+"_yes"]))
                for name, mask in masks.items():
                    if name in ("all","early"):
                        continue
                    sel = mask & np.isfinite(y)
                    rec = paired(x[sel], y[sel], g[sel], weights) if sel.any() else dict(n=0)
                    tables["conditional"].append(dict(**ctx, group=name, group_n=int(mask.sum()),
                                                      eligible=report["n"], **rec))
        for i,z in enumerate(base):
            flips = {k:int(x[i]-control[k][i]) for k,x in candidate.items()
                     if np.isfinite(x[i]) and x[i] != control[k][i]}
            if flips:
                tables["changes"].append(dict(support=s, **{k:z[k] for k in ("pair_id",*META)}, **flips))


def means(x, g, weights):
    count = weights @ np.bincount(g, minlength=weights.shape[1])
    total = weights @ np.bincount(g, weights=x, minlength=weights.shape[1])
    return np.divide(total, count, out=np.full(len(count), np.nan), where=count > 0)


def p95(x, g, weights):
    """Rerank each resampled arm before subtracting. Use NumPy linear interpolation."""
    idx = np.argsort(x)
    values, labels = x[idx], g[idx]
    result = np.full(len(weights), np.nan)
    for start in range(0, len(weights), 256):
        count = np.cumsum(weights[start:start+256,labels], axis=1, dtype=np.int32)
        valid = count[:,-1] > 0
        pos = .95*(count[valid,-1]-1)
        lo = (count[valid] <= np.floor(pos[:,None])).sum(1)
        hi = (count[valid] <= np.ceil(pos[:,None])).sum(1)
        result[start+np.flatnonzero(valid)] = values[lo]+(pos-np.floor(pos))*(values[hi]-values[lo])
    require(np.isclose(result[0], np.quantile(x,.95)), "p95 reconstruction")
    return result


def interval(dist):
    keep = dist[1:][np.isfinite(dist[1:])]
    require(np.isfinite(dist[0]) and keep.size > 0, "undefined contrast")
    lo,hi = np.quantile(keep, [.025,.975])
    return dict(contrast=float(dist[0]), lo=float(lo), hi=float(hi), draws=len(keep))


def drift_by_gpu(delta, gpu, active, early, g, weights):
    """Sensitivity only. Standardize each device's early difference to its continued count."""
    total, n = np.zeros(len(weights)), np.zeros(len(weights))
    for card in np.unique(gpu):
        mask = (gpu == card) & active
        ref = (gpu == card) & early
        if not (mask.any() and ref.any()):
            continue
        count = weights @ np.bincount(g[mask], minlength=weights.shape[1])
        diff = means(delta[mask], g[mask], weights)-means(delta[ref], g[ref], weights)
        ok = np.isfinite(diff)
        total[ok] += count[ok]*diff[ok]
        n[ok] += count[ok]
    return int(n[0]), np.divide(total, n, out=np.full(len(n),np.nan), where=n > 0)


def cost_row(head, mask, a, c):
    out = dict(**head, n=int(mask.sum()))
    for arm, rows in (("a",a),("c",c)):
        for k in COST:
            out[arm+"_"+k] = int(rows[k][mask].sum())
        out[arm+"_calls"] = out[arm+"_binary"] + out[arm+"_type"]
        if mask.any():
            out[arm+"_ms"] = float(rows["ms"][mask].mean())
            out[arm+"_p95"] = float(np.quantile(rows["ms"][mask], .95))
    out["wall_delta_sum"] = float((c["ms"][mask]-a["ms"][mask]).sum())
    out["wall_delta_per_request"] = out["wall_delta_sum"]/head["pool"]
    return out


def timing(rows, g, weights, tables):
    for s in SUPPORTS:
        base = rows[s,"a"]
        a, c = ({k:vector(rows[s,arm],k) for k in (*TIMES,*COST)} for arm in ARMS)
        gpu = np.array([z["gpu"] for z in base])
        roles = np.array([z["role"] for z in base])
        masks = alarm_groups(a["alarm"].astype(bool), c["alarm"].astype(bool), a["early"].astype(bool))
        for role in ("all", *ROLES):
            select = masks["all"] if role == "all" else roles == role
            ctx = dict(support=s, role=role, pool=int(select.sum()))
            for name,group in masks.items():
                mask = group & select
                head = dict(**ctx, group=name)
                tables["cost"].append(cost_row(head,mask,a,c))
                if not mask.any():
                    continue
                for k in TIMES:
                    if k == "tail_ms" and (mask & masks["early"]).any():
                        continue
                    x, y = c[k][mask], a[k][mask]
                    for stat,func in (("mean",means),("p95",p95)):
                        if stat == "p95" and (k != "ms" or name != "all"):
                            continue
                        u, v = func(x,g[mask],weights), func(y,g[mask],weights)
                        absolute = interval(u-v)
                        relative = interval((u-v)/v)
                        tables["timing"].append(dict(**head, metric=k, stat=stat, n=len(x),
                            value=u[0], control=v[0], faster=int((x < y).sum()), slower=int((x > y).sum()),
                            p50_c=np.median(x), p50_a=np.median(y), **absolute,
                            relative=relative["contrast"], rel_lo=relative["lo"], rel_hi=relative["hi"]))
                        if role != "all":
                            continue
                        values = dict(n=len(x), control=v[0], value=u[0])
                        if name == "continued" and k in ("tail_ms","visual_ms"):
                            test = screen("timing",s,k,dict(values,**absolute),"<",0,absolute["hi"])
                        elif name == "all" and k == "ms":
                            if stat == "mean":
                                # Relative mean must reach -2%. Exclusion of zero is for the ms difference.
                                test = screen("timing",s,"mean_ms_relative",dict(values,**relative),
                                              "<=",-.02,absolute["hi"])
                            else:
                                test = screen("timing",s,"p95_ms",dict(values,**absolute),"<=",0)
                        else:
                            continue
                        tables["screen"].append(test)
            early = select & masks["early"]
            for name in ("continued","continued_same"):
                active = select & masks[name]
                if not (active.any() and early.any()):
                    continue
                for k in ("ms","visual_ms"):
                    d = c[k]-a[k]
                    cont = means(d[active], g[active], weights)
                    ref = means(d[early], g[early], weights)
                    covered, adj = drift_by_gpu(d,gpu,active,early,g,weights)
                    report = interval(cont-ref)
                    tables["drift"].append(dict(**ctx, metric=k, group=name,
                        continued_n=int(active.sum()), early_n=int(early.sum()), continued_delta=cont[0],
                        early_delta=ref[0], **report, gpu_matched_n=covered, **(
                            {"gpu_"+f:v for f,v in interval(adj).items()} if covered else {})))
                    if role == "all" and name == "continued":
                        values = dict(report, n=int(active.sum()), early_n=int(early.sum()),
                                      value=cont[0], control=ref[0])
                        tables["screen"].append(screen("drift",s,k,values,"<",0))
            for axis, level, subset in split_groups(base, ("gpu","product","batch")):
                for name in ("all","continued","early"):
                    mask = select & subset & masks[name]
                    if not mask.any():
                        continue
                    head = dict(**ctx, axis=axis, level=level, group=name)
                    row = cost_row(head,mask,a,c)
                    for k in TIMES:
                        if k == "tail_ms" and name != "continued":
                            continue
                        row["delta_"+k] = float((c[k][mask]-a[k][mask]).mean())
                    tables["timing_strata"].append(row)


def analyze(data, samples, draws=DRAWS):
    base = data["R1","a"]
    products,g = np.unique([z["product"] for z in base],return_inverse=True)
    weights = bootstrap(len(products), draws, SEED)
    tables = defaultdict(list)
    quality(data,g,weights,tables)
    timing(samples,np.repeat(g,2),weights,tables)
    checks = tables["screen"]
    expected = {(part,s,k) for s in SUPPORTS for part,keys in (
        ("quality",LIMITS), ("timing",("tail_ms","visual_ms","mean_ms_relative","p95_ms")),
        ("drift",("ms","visual_ms"))) for k in keys}
    expected.update(("quality","both",k) for k in DUAL)
    require(len(checks) == len(expected)
            and {(z["section"],z["support"],z["metric"]) for z in checks} == expected,
            "missing or duplicate M10 checks")
    def key(z):
        return [z[k] for k in ("section","support","metric")]
    summary = dict(products=products.tolist(), weights_sha=sha(weights.tobytes()),
                   passed=all(z["passed"] for z in checks),
                   failed=[key(z) for z in checks if not z["passed"]],
                   interval_risk=[key(z) for z in checks if z["interval"] != "inside"])
    return tables,summary


def run(root,out):
    hashes = {}
    data, samples = load(root,hashes)
    tables, summary = analyze(data,samples)
    out.mkdir(exist_ok=False,parents=True)
    files = {}
    for name,rows in tables.items():
        if rows:
            path = out/(name+".csv")
            table(path,rows)
            files[path.name] = digest(path)
    helpers = ("inc_fuse","inc_fuse_stats","inc_guard_band_stats","inc_account","config","runlog")
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv), module=digest(__file__),
        helpers={k:digest(Path(__file__).with_name(k+".py")) for k in helpers},
        inputs=hashes, sha=files, manifest=MANIFEST, n=1080, draws=DRAWS, seed=SEED, **summary,
        quality="Frozen X, T5 10%. value=c, control=a. Contrasts c-a. Event counts, differences in fractions. "
        "Gained/lost count 0->1/1->0 even for errors. Both: V intersection, N union except any_hit/both_fp. "
        "Only located and joint require a quadrant. *_yes and offline *_diag restricted to continued. "
        "No offline diagnosis counted in timed calls. Pool includes all items of that role and support.",
        timing="Each request is one view and support. Per-arm medians of three. ms = synchronized wall, "
        "visual_ms = complete visual path, tail_ms = block 25 through merger on continued requests. "
        "P95 is a difference of marginal quantiles. Relative change=(c-a)/a. Both_alarm, neither "
        "(including early), a_only and c_only partition requests. continued_same excludes alarm changes. "
        "Wall contribution = group sum of paired deltas divided by pool. Other groups overlap.",
        decision="Screen requires every passed flag. Unit applies to contrast and limits. Value/control are "
        "event counts for quality, c/a milliseconds for timing, continued/early c-a milliseconds for drift. "
        "Quality, P95 and drift use points. Both visual segments and all-request mean also require upper ms "
        "difference bound < 0. GPU-standardized sensitivity compares to early on each card weighted by its continued "
        "count on common devices. Check same-alarm costs before attributing wall gains to MLP alone.",
        uncertainty="Paired whole products, original draw excluded from percentile intervals, empty groups "
        "omitted per draw. Fixed GPU assignments and calibration. Descriptive 95%, no multiplicity correction. "
        "Exposed discovery samples. Passing does not establish noninferiority or reverse M8."))
    print(out, "passed", summary["passed"], "failed",summary["failed"], "risks",summary["interval_risk"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(),args.out.resolve())
