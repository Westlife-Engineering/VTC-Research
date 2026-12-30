"""N2. Ordering by filename suffix and within-camera V x N score comparisons.

Suffixes are naive calendar times, not verified acquisition times. Neither support
is used for defining the time windows. A camera's unrestricted reference includes
even the files with unparseable suffixes. No image, model or threshold is read.
"""
from collections import defaultdict
from datetime import datetime
from pathlib import PurePath

import numpy as np

from .inc_stats import bootstrap


def _stamp(name):
    raw = PurePath(name).stem[-14:]
    if len(raw) == 14 and raw.isascii() and raw.isdigit():
        try:
            return datetime.strptime(raw, "%Y%m%d%H%M%S")
        except ValueError:
            pass
    return None


def _seconds(t):
    # Use an ordinal rather than the host's local time zone or DST rules.
    return t.toordinal()*86400 + t.hour*3600 + t.minute*60 + t.second if t else 0


def _order(delta):
    """Strict separation is stronger than a high probability of V being later."""
    if not delta.size:
        return dict(order=None, time_auc=None, gap_s=None)
    lo, hi = int(delta.min()), int(delta.max())
    return dict(order="V_later" if lo > 0 else "V_earlier" if hi < 0 else "mixed_or_tied",
                time_auc=float((1 + np.sign(delta).mean()) / 2), gap_s=max(lo, -hi, 0))


def _ranges(stamps):
    row = {}
    for side, values in stamps.items():
        valid = [t for t in values if t]
        row.update({side: len(values), "bad_"+side: len(values)-len(valid),
                    "first_"+side: min(valid).isoformat() if valid else None,
                    "last_"+side: max(valid).isoformat() if valid else None})
    return row


def _windows(key, block):
    stamps = {s: [_stamp(r["view_"+s]) for r in block] for s in ("v", "n")}
    v, n = (np.array([_seconds(t) for t in stamps[s]], dtype=np.int64) for s in ("v", "n"))
    delta = v[:, None] - n
    valid = (v[:, None] != 0) & (n != 0)
    same = valid & ((v[:, None] // 86400) == (n // 86400))
    windows = dict(all=np.ones_like(valid), valid=valid, unparsed=~valid, same=same,
                   different=valid & ~same, m60=valid & (abs(delta) <= 3600),
                   m10=valid & (abs(delta) <= 600))
    calendar = []
    dates = sorted({t.date().isoformat() if t else "unparsed" for ts in stamps.values() for t in ts})
    for day in dates:
        daily = {s: [t for t in ts if (t.date().isoformat() if t else "unparsed") == day]
                 for s, ts in stamps.items()}
        vd, nd = ([ _seconds(t) for t in daily[s] if t] for s in ("v", "n"))
        diff = np.subtract.outer(vd, nd)
        calendar.append(dict(**key, date=day, **_ranges(daily), crosses=diff.size, **_order(diff)))
    shared = [z for z in calendar if z["crosses"]]
    assert sum(z["crosses"] for z in shared) == same.sum()
    timing = _order(delta[valid])
    common = _order(delta[same])
    cov = dict(**key, **_ranges(stamps), **{k:int(mask.sum()) for k,mask in windows.items()},
               **timing, same_order=common["order"], same_time_auc=common["time_auc"],
               shared_days=len(shared), separated_days=sum(z["gap_s"] > 0 for z in shared))
    return windows, calendar, cov


def _time_summary(product, rows):
    result = dict(product=product, cameras=len(rows))
    for k in ("v", "n", "bad_v", "bad_n", "all", "valid", "unparsed", "same", "different", "m60", "m10"):
        result[k] = sum(z[k] for z in rows)
    for prefix in ("", "same_"):
        probs = [z[prefix+"time_auc"] for z in rows if z[prefix+"time_auc"] is not None]
        result[prefix+"cameras_valid"] = len(probs)
        result[prefix+"time_auc"] = float(np.mean(probs)) if probs else None
        result[prefix+"separation"] = float(np.mean([max(p, 1-p) for p in probs])) if probs else None
        for direction in ("V_later", "V_earlier"):
            result[prefix+direction] = sum(z[prefix+"order"] == direction for z in rows)
    result["each_day_separate"] = sum(0 < z["shared_days"] == z["separated_days"] for z in rows)
    return result


def _score(rows, windows):
    names = sorted(rows[0]["scores"])
    values = np.asarray([[z["scores"][k] for k in names] for z in rows], dtype=float)
    if values.shape != (len(rows), len(names), 2) or not np.isfinite(values).all():
        raise ValueError("need finite V and N scores")
    v, n = values[:, :, 0], values[:, :, 1]
    wins = (v[:,None,:] > n) + .5 * (v[:,None,:] == n)
    base = wins.mean(axis=(0,1))
    for scope, mask in windows.items():
        count = int(mask.sum())
        if not count:
            continue
        restricted = wins[mask].mean(axis=0)
        info = dict(scope=scope, crosses=count, all_crosses=mask.size,
                    v=int(mask.any(axis=1).sum()), n=int(mask.any(axis=0).sum()))
        for k, a, b in zip(names, restricted, base, strict=True):
            yield dict(**info, signal=k, value=float(a), base=float(b), delta=float(a-b))


def _summary(rows):
    result = dict(cameras=len(rows), products=len({r["product"] for r in rows}))
    for key in ("crosses", "all_crosses", "v", "n"):
        result[key] = sum(r[key] for r in rows)
    for key in ("value", "base", "delta"):
        result[key] = float(np.mean([r[key] for r in rows])) if rows else None
    return result


def aggregate(cases):
    """Return six CSV-ready tables. Bootstrap paired deltas over all 18 products."""
    groups = defaultdict(lambda: defaultdict(dict))
    seen = set()
    signals = {}
    for row in cases:
        s, pid = row["support"], row["pair_id"]
        if s not in ("R1", "R2") or (s, pid) in seen:
            raise ValueError("invalid support or duplicate pair")
        seen.add((s, pid))
        names = set(row["scores"])
        if not names or names != signals.setdefault(s, names):
            raise ValueError("inconsistent scores within a support")
        groups[row["product"], row["camera"]][s][pid] = row
    products = sorted({p for p, _ in groups})
    if len(products) != 18 or any(sum(p == t for p, _ in groups) != 5 for t in products):
        raise ValueError("expected 18 products with five cameras each")
    coverage, calendar, camera = [], [], []
    strata = defaultdict(list)
    for (p, c), group in sorted(groups.items()):
        if group["R1"].keys() != group["R2"].keys():
            raise ValueError("unpaired supports")
        ids = sorted(group["R1"])
        for pid in ids:
            if any(group["R1"][pid][k] != group["R2"][pid][k] for k in ("view_v", "view_n", "batch")):
                raise ValueError("query differs between supports")
        key = dict(product=p, camera=c)
        windows, days, cov = _windows(key, [group["R1"][i] for i in ids])
        coverage.append(cov)
        calendar.extend(days)
        for s in ("R1", "R2"):
            for obs in _score([group[s][i] for i in ids], windows):
                z = dict(**key, support=s, **obs)
                camera.append(z)
                strata[s, z["signal"], z["scope"]].append(z)

    time = [_time_summary("all", coverage)]
    time.extend(_time_summary(p, [z for z in coverage if z["product"] == p]) for p in products)
    main, detail = [], []
    weights = bootstrap(len(products), 4000, 42)[1:]
    for s, names in sorted(signals.items()):
        for name in sorted(names):
            for scope in windows:
                key = dict(support=s, signal=name, scope=scope)
                rows = strata[s, name, scope]
                by = defaultdict(list)
                for row in rows:
                    by[row["product"]].append(row)
                for p in products:
                    if by[p]:
                        detail.append(dict(**key, product=p, **_summary(by[p])))
                # Keep cameras equally weighted even when products lose different
                # numbers of cameras. Undefined bootstrap draws are counted separately.
                den = weights @ np.array([len(by[p]) for p in products])
                num = weights @ np.array([sum(r["delta"] for r in by[p]) for p in products])
                draws = num[den > 0] / den[den > 0]
                lo, hi = np.quantile(draws, [.025, .975]) if len(draws) and len({r["product"] for r in rows}) >= 2 else (None,None)
                main.append(dict(**key, **_summary(rows), lo=lo, hi=hi, valid_draws=len(draws)))
    return {"days-main":main, "days-product":detail, "days-camera":camera,
            "days-coverage":coverage, "days-calendar":calendar, "days-time":time}
