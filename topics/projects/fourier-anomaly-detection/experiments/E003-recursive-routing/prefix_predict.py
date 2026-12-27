"""D129. Within-product, within-branch concordance at frozen development decisions."""
from fractions import Fraction
from numbers import Real
import math

import numpy as np

import paired as p
from paired import check


TABLES = ("predict", "predict_strata", "predict_omit")
SIGNALS = ("radius", "mean", "shift", "risk")
OUTCOMES = ("sensitivity", "benefit")
CONDITIONS = ("all", "same_label")
BRANCHES = ("L", "H")


def _index(items):
    ids, groups = {}, {}
    for r in items:
        p.identifiers(r)
        check(r["role"] == "A" and r["id"] not in ids, "expected unique A observations")
        check(r["branch"] in BRANCHES, "bad original branch")
        check(groups.setdefault(r["group_id"], p.product(r)) == p.product(r), "group crosses product")
        for k in ("short", "long", *SIGNALS):
            val = r.get(k)
            check(isinstance(val, Real) and not isinstance(val, bool) and math.isfinite(val),
                  "nonfinite or invalid "+k)
        for k in ("call_short", "call_long"):
            check(isinstance(r.get(k), (bool, np.bool_)), "invalid "+k)
        ids[r["id"]] = r
    check(bool(ids), "empty development sample")
    parts = p.bucket([ids[i] for i in sorted(ids)], p.product)
    return parts, p.bucket(sorted(parts), lambda key: key[0])


def _targets(rows):
    # Feasibility of one strict product cutoff, without fitting one from A.
    obs = [(float(r[k]), r["call_"+k]) for r in rows for k in ("short", "long")]
    check(max((x for x, on in obs if not on), default=-math.inf)
          < min((x for x, on in obs if on), default=math.inf), "inconsistent frozen calls")
    # Rank the exact difference of the stored binary values. No epsilon for ties.
    magnitude = [abs(Fraction(float(r["long"]))-Fraction(float(r["short"]))) for r in rows]
    rank = {z: i for i, z in enumerate(sorted(set(magnitude)))}
    sensitivity = np.array([rank[z] for z in magnitude])
    changed = np.array([r["call_short"] != r["call_long"] for r in rows])
    gain = np.array([r["call_long"] == bool(r["label"]) for r in rows])
    return {"sensitivity": (sensitivity, np.ones(len(rows), bool)), "benefit": (gain, changed)}


def _counts(i, j, signals, weight):
    """i has the larger outcome. Rows of weight are images, columns are paired draws."""
    # Restrict the temporary pair x draw arrays to 512 rows. Multiplicities are
    # bounded by the total number of groups, which is <= the number of images.
    counts = np.zeros((len(SIGNALS), 3, weight.shape[1]), dtype=np.int64)
    for start in range(0, len(i), 512):
        a, b = i[start:start+512], j[start:start+512]
        mass = weight[a]*weight[b]
        total = mass.sum(axis=0, dtype=np.int64)
        for k, (x, y) in enumerate(zip(signals[a].T, signals[b].T)):
            win = mass[x > y].sum(axis=0, dtype=np.int64)
            tie = mass[x == y].sum(axis=0, dtype=np.int64)
            counts[k, 0] += win
            counts[k, 1] += total-win-tie
            counts[k, 2] += tie
    return counts


def _cells(keep, response, labels, groups, signals, weight):
    """Partition eligible pairs by 0, 1 or 2 positives, counting each pair once."""
    ix = np.flatnonzero(keep)
    a, b = np.triu_indices(len(ix), k=1)
    a, b = ix[a], ix[b]
    cross = groups[a] != groups[b]
    distinct = response[a] != response[b]
    valid = cross & distinct
    left = response[a] > response[b]
    hi, lo = np.where(left, a, b), np.where(left, b, a)
    category = labels[a]+labels[b]  # int8, not bool
    parts = []
    for k in range(3):
        which = valid & (category == k)
        parts.append(_counts(hi[which], lo[which], signals, weight))
    for condition, label, n, pair_mask, counts in (
        ("all", "*", len(ix), np.ones(len(a), bool), sum(parts)),
        ("same_label", "normal", int((labels[ix] == 0).sum()), category == 0, parts[0]),
        ("same_label", "abnormal", int((labels[ix] == 1).sum()), category == 2, parts[2]),
    ):
        ok = valid & pair_mask
        used = np.unique(np.r_[a[ok], b[ok]])
        same_group = int((pair_mask & ~cross).sum())
        ties = int((pair_mask & cross & ~distinct).sum())
        check(n*(n-1)//2 == same_group + ties + ok.sum()
              and (counts[:, :, 0].sum(1) == ok.sum()).all(), "pair accounting")
        stats = dict(n=n, n_used=len(used), possible_pairs=n*(n-1)//2,
                     same_group_pairs=same_group, outcome_ties=ties,
                     strata=int(ok.any()), products=int(ok.any()))
        yield condition, label, stats, counts


def _combine(cells, product=False):
    stats = {k: sum(s[k] for s, _ in cells) for k in cells[0][0]}
    if product:
        stats["products"] = int(stats["strata"] > 0)
    return stats, sum(m for _, m in cells)


def _points(meta, stats, counts):
    for signal, values in zip(SIGNALS, counts):
        win, loss, tie = map(int, values)
        n = win+loss+tie
        check(n == stats["possible_pairs"]-stats["same_group_pairs"]-stats["outcome_ties"],
              "inconsistent denominator")
        yield dict(**meta, signal=signal, **stats, pairs=n, concordant=win, discordant=loss,
                   tie=tie, probability=(2*win+tie)/(2*n) if n else None)


def _product(rows, rng, out):
    ds, name = p.product(rows[0])
    # Draw once on the complete product before any restriction on branch, label or flips.
    dtype = np.int32 if len(rows)**2 <= np.iinfo(np.int32).max else np.int64
    weight = np.ascontiguousarray(p.weights(rows, rng)[0][:p.BASE].T, dtype=dtype)
    labels = np.array([r["label"] for r in rows], np.int8)
    groups = np.array([r["group_id"] for r in rows])
    gates = np.array([r["branch"] for r in rows])
    signals = np.array([[r[k] for k in SIGNALS] for r in rows], float)
    result = {}
    for outcome, (response, active) in _targets(rows).items():
        cells = {key: [] for key in CONDITIONS}
        for side in BRANCHES:
            keep = active & (gates == side)
            for cond, label, stats, counts in _cells(keep, response, labels, groups, signals, weight):
                meta = dict(dataset=ds, outcome=outcome, condition=cond, product=name,
                            branch=side, label=label)
                out["predict_strata"].extend(_points(meta, stats, counts[:, :, 0]))
                cells[cond].append((stats, counts))
        for cond in CONDITIONS:
            result[outcome, cond] = _combine(cells[cond], product=True)
    return result


def _summarize(meta, cells, out):
    stats, counts = _combine(list(cells.values()))
    full = list(_points(meta, stats, counts[:, :, 0]))
    for row, (win, loss, tie) in zip(full, counts):
        ci = p.interval(p.divide(2*win+tie, 2*(win+loss+tie)))
        check(ci.pop("point") == row["probability"], "pooled probability")
        row.update(**ci, incomplete=ci["valid"] != p.REPS,
                   degenerate=bool(ci["valid"] and ci["lo"] == ci["hi"]))
        out["predict"].append(row)
    for name, (local, mass) in cells.items():
        other = {k: stats[k]-local[k] for k in stats}
        points = _points(dict(**meta, removed=name), other, counts[:, :, 0]-mass[:, :, 0])
        for original, row in zip(full, points):
            prior = original["concordant"]-original["discordant"]
            after = row["concordant"]-row["discordant"]
            row.update(original=original["probability"],
                       reversal=prior*after < 0 if row["pairs"] else None)
            out["predict_omit"].append(row)


def evaluate(items, *, stop=lambda: None):
    """Return flat D129 tables. Parent identity, signal construction and cut provenance are external."""
    check((p.SEED, p.REPS) == (42, 2000), "D129 bootstrap design")
    parts, datasets = _index(items)
    rng = np.random.default_rng(np.random.SeedSequence(p.SEED).spawn(2)[0])
    out = {name: [] for name in TABLES}
    for ds, keys in datasets.items():
        products = {}
        for key in keys:
            stop()
            products[key[1]] = _product(parts[key], rng, out)
        for outcome in OUTCOMES:
            for cond in CONDITIONS:
                cells = {name:prod[outcome, cond] for name, prod in products.items()}
                _summarize(dict(dataset=ds, outcome=outcome, condition=cond), cells, out)
    return out
