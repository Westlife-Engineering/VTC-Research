"""D132. Post-hoc paired latency diagnostics on the accepted TA07 A requests.

All differences are candidate minus reference in ms. Ratios divide marginal
quantiles. A splice selects another measured request of the same image/pass
by the original branch. It is descriptive and has no online timing claim.
"""
import numpy as np

from clock_effects import pools
import paired as p
from paired import check
import timing_sensitivity as events


TABLES = ("cost", "deletion", "mixture")
LONG, SHORT = "r94_11", "b109_short"
DYNAMIC = ("b109_H_short", "b109_L_short")
ARMS = (LONG, SHORT, *DYNAMIC)
SHORT_ON = dict(zip(DYNAMIC, ("H", "L")))


def _verify(rows, data, warnings):
    check((p.SEED, p.REPS, p.BASE) == (42, 2000, 2001), "draw protocol")
    check(len(data) == len(rows) and set(data) == {r["id"] for r in rows}, "request roster")
    check({r["dataset"] for r in rows} == {"MVTec", "VisA"}, "timing datasets")
    check(all(i in data and type(j) is int and j in (0, 1) and (j, a) in data[i]
              for i, j, a in warnings), "unknown warning")
    groups = {}
    for r in rows:
        sid, g = r["id"], r["group_id"]
        check(r["role"] == "A" and groups.setdefault(g, p.product(r)) == p.product(r), "role or group")
        d = data[sid]
        check(all((j, a) in d for j in (0, 1) for a in ARMS), "missing request")
        full, short = d[0, LONG], d[0, SHORT]
        b = full["branch"]
        s = full["signals"]
        check(np.isfinite([s["pool"], s["cut"]]).all() and
              b == ("H" if s["pool"] >= s["cut"] else "L"), "original branch")
        action = "X_OO_8_FO" if b == "H" else "X_RO_2_FO"
        for a in ARMS:
            k = 72 if a == SHORT or SHORT_ON.get(a) == b else 192
            peer = short if k == 72 else full
            for j in (0, 1):
                v = d[j, a]
                check((v["id"], v["arm"], v["pass_id"], v["role"], v["sha256"]) ==
                      (sid, a, j, "A", r["sha256"]), "wrong request")
                check(type(v["end_ns"]) is type(v["start_ns"]) is int and
                      0 < v["ms"] == (v["end_ns"] - v["start_ns"])/1e6, "clock units")
                check(v["signals"] == s and v["branch"] == b and v["action"] == action
                      and v["steps"] == v["k"] == k and v["tracks"] == {action: k}, "route/length")
                sel = v["selected"]
                check(len(sel) == k and sel == sorted(set(sel)) and 0 <= sel[0] <= sel[-1] < 576
                      and all(type(i) is int for i in sel), "selection")
                check(v["score"] == v["yes"] - v["no"] and np.isfinite(v["score"])
                      and all(v[key] == peer[key] for key in ("selected", "position_hash", "score", "yes", "no")),
                      "equal length output")
        check(set(short["selected"]) < set(full["selected"]) and
              short["position_hash"] != full["position_hash"], "non-nested budgets")


def _cost(ds, part, w, a, ref, branch, mode, keep, high, short, x, y):
    # Draw full groups, then retain their surviving requests. Neither passes
    # nor the H/L counts are independently resampled or fixed by hand.
    if mode != "all":
        w = w[:1]
    n = keep.reshape(-1, 2).sum(1)
    row = dict(dataset=ds, candidate=a, reference=ref, branch=branch, filter=mode,
               total=len(keep), observations=int(keep.sum()), removed=int((~keep).sum()),
               images=int((n > 0).sum()), groups=len({r["group_id"] for r, k in zip(part, n) if k}),
               forward=int(keep[0::2].sum()), reverse=int(keep[1::2].sum()),
               both_passes=int((n == 2).sum()), one_pass=int((n == 1).sum()),
               n_H=int((keep & high).sum()), n_L=int((keep & ~high).sum()),
               n_short=int((keep & short).sum()), n_long=int((keep & ~short).sum()))
    delta = np.where(keep, x-y, 0.).reshape(-1, 2).sum(1)
    values = dict(mean_delta=p.divide(w @ delta, w @ n),
                  matched_p50=events.quantiles(x-y, w, keep)["p50"])
    left, right = (events.quantiles(v, w, keep) for v in (x, y))
    for q in ("p50", "p95"):
        values["candidate_"+q] = left[q]
        values["reference_"+q] = right[q]
        values["ratio_"+q] = p.divide(left[q], right[q])
    for key, v in values.items():
        ci = p.interval(v)
        if mode != "all":
            ci.update(lo=None, hi=None, valid=None)
        row.update({key+"_"+field: value for field, value in ci.items()})
    return row, values


def _delete(ds, a, part, w, high, values):
    # A group spanning both branches is one joint omission, never two.
    labels = []
    seen = set()
    groups = p.bucket(range(len(part)), lambda i: part[i]["group_id"])
    for weights in w[p.BASE:]:
        gone = np.flatnonzero(weights == 0)
        check(len(gone) and np.all(weights <= 1), "invalid deletion")
        g = part[gone[0]]["group_id"]
        check(g not in seen and groups[g] == gone.tolist(), "incomplete deleted group")
        seen.add(g)
        mask = high[2*gone]
        labels.append("H" if mask.all() else "L" if not mask.any() else "mixed")
    check(seen == set(groups), "missing deletion")
    ratio = values["ratio_p50"]
    for b in ("*", "H", "L", "mixed"):
        idx = np.array([b == "*" or label == b for label in labels])
        ok = idx & np.isfinite(ratio[p.BASE:])
        passing = ratio[p.BASE:][ok] <= .95
        row = dict(dataset=ds, candidate=a, reference=LONG, deleted_branch=b, deletions=int(idx.sum()),
                   valid=int(ok.sum()), le_095=int(passing.sum()), gt_095=int((~passing).sum()),
                   full_le_095=bool(ratio[0] <= .95), flips=int((passing != (ratio[0] <= .95)).sum()))
        for key in ("mean_delta", "ratio_p50", "ratio_p95"):
            v = values[key][p.BASE:][ok]
            row[key+"_min"] = float(v.min()) if len(v) else None
            row[key+"_max"] = float(v.max()) if len(v) else None
        yield row


def _mixture(ms, high):
    """Median brackets in stable dataset/id/pass order. Report ties from both branches."""
    for a in ARMS:
        x = ms[a]
        if a in DYNAMIC:
            short = high if SHORT_ON[a] == "H" else ~high
            low, tall = x[short], x[~short]
        else:
            low, tall = ms[SHORT], ms[LONG]
        u, v = events.percentile(low, 95), events.percentile(tall, 5)
        row = dict(dataset="mixed", arm=a, observations=len(x),
                   short_source=a if a in DYNAMIC else SHORT, long_source=a if a in DYNAMIC else LONG,
                   short_observations=len(low), long_observations=len(tall),
                   short_p95=u, long_p05=v, short_p95_minus_long_p05=None if None in (u, v) else u-v)
        order = np.argsort(x, kind="stable")
        m = len(x)//2
        for side, i in zip(("left", "right"), order[m-1:m+1]):
            row[side+"_ms"] = float(x[i])
            row[side+"_branch"] = "H" if high[i] else "L"
            row[side+"_tied_H"] = int(((x == x[i]) & high).sum())
            row[side+"_tied_L"] = int(((x == x[i]) & ~high).sum())
        yield row


def evaluate(rows, data, warnings, stop=lambda: None):
    """Return flat tables. n_H/n_L and n_short/n_long count paired pass observations."""
    rows = sorted(rows, key=lambda r: r["id"])
    _verify(rows, data, warnings)
    out = {k: [] for k in TABLES}
    for ds, part, w in pools(rows):
        order = [(r["id"], j) for r in part for j in (0, 1)]
        high = np.array([data[i][j, LONG]["branch"] == "H" for i, j in order])
        ms = {a: np.array([data[i][j, a]["ms"] for i, j in order], float) for a in ARMS}
        flags = {a: np.array([(i, j, a) in warnings for i, j in order]) for a in ARMS}
        if ds == "mixed":
            out["mixture"].extend(_mixture(ms, high))
        for a in DYNAMIC:
            short = high if SHORT_ON[a] == "H" else ~high
            splice = np.where(short, ms[SHORT], ms[LONG])
            for ref, y in ((LONG, ms[LONG]), ("splice", splice)):
                masks = {("*", "all"): np.ones_like(high)}
                if ds == "mixed":
                    masks["H", "all"], masks["L", "all"] = high, ~high
                    if ref == LONG:
                        masks.update({("*", mode): keep for mode, keep in events.masks(flags[a], flags[ref]).items()})
                for (branch, mode), keep in masks.items():
                    stop()
                    row, values = _cost(ds, part, w, a, ref, branch, mode, keep, high, short, ms[a], y)
                    out["cost"].append(row)
                    if (ref, branch, mode) == (LONG, "*", "all"):
                        out["deletion"].extend(_delete(ds, a, part, w, high, values))
    return out
