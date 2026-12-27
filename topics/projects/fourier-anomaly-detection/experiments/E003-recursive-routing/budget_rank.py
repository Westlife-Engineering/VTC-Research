"""D124. Reconstruct R109 product AUROC changes from four original-gate pair types."""
from __future__ import annotations

import csv
from fractions import Fraction
import json
import math
from pathlib import Path
import sys

import numpy as np

import budget_value as value
import paired as p
from paired import check

LONG = "r69_mad"
PAIRS = (("b109_H_short", LONG), ("b109_L_short", LONG), ("b109_short", LONG),
         ("b109_L72", "X_RO_2_FO"), ("b109_H72", "X_OO_8_FO"))
ARMS = tuple(dict.fromkeys(a for pair in PAIRS for a in pair))
CELLS = ("total", "LL", "LH", "HL", "HH")
TABLES = ("compact", "products", "leave_product")
# Reference sign first, then candidate. L = loss, T = tie, W = win for the positive.
FLOW = tuple("rank_"+a+b for a in "LTW" for b in "LTW")


def config(name="D124"):
    inputs = ["R01", "R69", "R109"]
    return dict(name=name, kind="analysis", program="budget_rank.py", decision="records/D124.md",
                parents=[*inputs, "S109", "D109j"], pred=inputs, samples=["A", "calibration"],
                code=["paired.py", "budget_source.py", "budget_effects.py", "budget_value.py",
                      "budget_shuffle.py", "budget_anchors.py", "reference_tables.py", "tables.py",
                      "test_budget_rank.py", "BUDGET_RANK.md", "STATS.md", "records/R109.md"],
                seed=42, reps=2000, reserve_bytes=100_000_000,
                outputs=["summary.json", *(k+".csv" for k in TABLES)])


def _scores(rows, branch):
    def col(k):
        return np.array([r[k] for r in rows], float)
    short, long = col("short"), col("long")
    return {"b109_H_short": np.where(branch == "H", short, long),
            "b109_L_short": np.where(branch == "L", short, long),
            "b109_short": short, LONG: long, "b109_L72": col("ls"), "X_RO_2_FO": col("ll"),
            "b109_H72": col("hs"), "X_OO_8_FO": col("hl")}


def _cell(scores, pos, neg, groups, w):
    """Bootstrap via paired.auc, plus an independent exact enumeration at the point."""
    n = w[:, pos].sum(1)*w[:, neg].sum(1)
    keep = pos | neg
    sub = w[:, keep]
    wins, relation = {}, {}
    for arm, s in scores.items():
        auc, eligible = p.auc(s[keep], pos[keep], sub)
        check(np.array_equal(eligible, n > 0), "different AUROC support")
        # Twice the number of wins (ties count one), always integral.
        exact = 2*n*np.nan_to_num(auc)
        wins[arm] = np.rint(exact).astype(np.int64)
        check(np.all(np.abs(exact-wins[arm]) < 1e-6), "nonintegral pair mass")
        a, b = s[pos, None], s[None, neg]
        rank = (a > b).astype(np.int8) + (a >= b)
        check(rank.sum() == wins[arm][0], "point win count")
        relation[arm] = rank.ravel()
    flow = {}
    for pair in PAIRS:
        a, b = pair
        bins = np.bincount(3*relation[b]+relation[a], minlength=9)
        check(bins.sum() == n[0], "missing transition")
        flow[pair] = bins
    return dict(n=n, wins=wins, flow=flow, pos=int(pos.sum()), neg=int(neg.sum()),
                gp=len(set(groups[pos])), gn=len(set(groups[neg])))


def _product(rows, rng):
    w = p.weights(rows, rng)[0][:p.BASE]
    y = np.array([r["label"] for r in rows], bool)
    branch = np.array([r["branch"] for r in rows])
    groups = np.array([r["group_id"] for r in rows])
    scores = _scores(rows, branch)
    out = {}
    for kind, positive in (("all", y), ("tiny", np.array([r["tiny"] for r in rows]))):
        cells = {"total": _cell(scores, positive, ~y, groups, w)}
        for key in CELLS[1:]:
            cells[key] = _cell(scores, positive & (branch == key[0]),
                               ~y & (branch == key[1]), groups, w)
        parts = [cells[k] for k in CELLS[1:]]
        total = cells["total"]
        check(np.array_equal(sum(c["n"] for c in parts), total["n"]), "pair denominator")
        for item in ("wins", "flow"):
            for key, expected in total[item].items():
                check(np.array_equal(sum(c[item][key] for c in parts), expected), "pair partition drift")
        for side, moving, fixed in (("H", 0, 4), ("L", 1, 3)):
            within = cells[side*2]
            for pair in (PAIRS[moving], PAIRS[2]):
                for arm, control in zip(pair, PAIRS[fixed]):
                    check(np.array_equal(within["wins"][arm], within["wins"][control]),
                          "same action on this branch")
                check(np.array_equal(within["flow"][pair], within["flow"][PAIRS[fixed]]),
                      "same action rank transitions")
            a, b = PAIRS[1-moving]
            check(np.array_equal(within["wins"][a], within["wins"][b]), "inactive side changed")
            check(within["flow"][a, b][::4].sum() == within["n"][0], "inactive side flips")
        out[kind] = cells
    return out


def _fraction(cell, pair, denominator):
    a, b = pair
    delta = int(cell["wins"][a][0] - cell["wins"][b][0])
    return Fraction(50*delta, int(denominator[0])) if denominator[0] else None


def _stats(entries, pair, cell, *, conditional=False):
    """All products have a total denominator. Conditionals require every supported cell."""
    a, b = pair
    if not entries:
        return np.full(p.BASE, np.nan), np.full(p.BASE, np.nan)
    denom = cell if conditional else "total"
    def term(prod, arm):
        return p.divide(prod[cell]["wins"][arm], 2*prod[denom]["n"])
    # Same product order and arithmetic as paired.quality_table. No nanmean in sparse draws.
    return tuple(100*(sum(term(prod, arm) for prod in entries)/len(entries)) for arm in (a, b))


def _interval(draws, exact):
    ci = p.interval(draws)
    if exact is not None:
        check(math.isclose(ci["point"], float(exact), abs_tol=1e-10), "point calculation")
        ci["point"] = float(exact)
    else:
        check(ci["point"] is None and ci["valid"] == 0, "absent point")
    ci["incomplete"] = ci["valid"] != p.REPS
    ci["degenerate"] = bool(ci["valid"] and ci["lo"] == ci["hi"])
    return ci


def _mean(values):
    vals = [v for v in values if v is not None]
    return sum(vals)/len(vals) if vals else None


def _row(products, key, pair, meta):
    """Point contributions, ranking flips and uncertainty for a product or one whole dataset."""
    names = [name for name, x in products.items() if x["total"]["n"][0]]
    present = [name for name in names if products[name][key]["n"][0]]
    entries = [products[name] for name in names]
    local = [products[name] for name in present]
    cells = [x[key] for x in entries]
    vs = {name: _fraction(products[name][key], pair, products[name]["total"]["n"]) for name in names}
    within = [_fraction(x[key], pair, x[key]["n"]) for x in local]
    point = _mean(vs.values())
    a, b = _stats(entries, pair, key)
    u, v = _stats(local, pair, key, conditional=True)
    ci = _interval(a-b, point)
    own = _interval(u-v, _mean(within))
    flow = sum((c["flow"][pair] for c in cells), np.zeros(9, np.int64))
    strict = _mean(Fraction(100*int(c["flow"][pair][2]-c["flow"][pair][6]), int(x["total"]["n"][0]))
                   for x, c in zip(entries, cells))
    share = _mean(Fraction(100*int(c["n"][0]), int(x["total"]["n"][0]))
                  for x, c in zip(entries, cells))
    def scalar(x):
        return None if x is None else float(x)
    r = dict(**meta, candidate=pair[0], reference=pair[1], cell=key, **ci,
             conditional_point=own["point"], conditional_lo=own["lo"], conditional_hi=own["hi"],
             conditional_valid=own["valid"], conditional_incomplete=own["incomplete"],
             conditional_degenerate=own["degenerate"], weight_pct=scalar(share),
             candidate_pp=scalar(a[0]) if entries else None, reference_pp=scalar(b[0]) if entries else None,
             strict_pp=scalar(strict), tie_pp=scalar(point-strict) if entries else None,
             total_products=len(products), eligible=len(entries), supported=len(local),
             sparse=sum(min(x[key]["gp"], x[key]["gn"]) < 2 for x in local),
             pairs=int(flow.sum()), total_pairs=sum(int(x["total"]["n"][0]) for x in entries),
             **dict(zip(FLOW, map(int, flow))))
    return r, vs


def _leave_one(names, values, meta):
    original = _mean(values.values())
    for removed in names:
        after = _mean(v for name, v in values.items() if name != removed)
        yield dict(**meta, removed=removed, supported_before=len(values),
                   removed_eligible=removed in values,
                   point=float(after) if after is not None else None,
                   reversal=bool(after*original < 0) if after is not None else None,
                   to_zero=bool(after == 0 and original) if after is not None else None)


def evaluate(items, *, stop=lambda: None):
    """Accept the exact D109j input schema. No calibration score enters any rank comparison."""
    parts, datasets = value._index(items)
    rng = np.random.default_rng(np.random.SeedSequence(p.SEED).spawn(2)[0])
    out = {k: [] for k in TABLES}
    for ds, keys in datasets.items():
        by_product = {}
        for _, name in keys:
            stop()
            by_product[name] = _product(parts[ds, name, "A"], rng)
        for kind in ("all", "tiny"):
            products = {name: obj[kind] for name, obj in by_product.items()}
            for pair in PAIRS:
                for cell in CELLS:
                    meta = dict(dataset=ds, kind=kind)
                    for name, entry in products.items():
                        r, _ = _row({name: entry}, cell, pair, dict(**meta, product=name))
                        c = entry[cell]
                        r.update(positives=c["pos"], negatives=c["neg"], positive_groups=c["gp"],
                                 negative_groups=c["gn"])
                        out["products"].append(r)
                    row, vs = _row(products, cell, pair, meta)
                    leave = list(_leave_one(products, vs, dict(**meta, candidate=pair[0], reference=pair[1],
                                                               cell=cell, original=row["point"])))
                    keep = [r["point"] for r in leave if r["point"] is not None]
                    row.update(drop_min=min(keep, default=None), drop_max=max(keep, default=None),
                               drop_valid=len(keep), reversed_products=sum(bool(r["reversal"]) for r in leave))
                    out["compact"].append(row)
                    out["leave_product"].extend(leave)
    return out


def _close(a, b):
    check((a is None and b is None) or
          (a is not None and b is not None and math.isclose(a, b, abs_tol=1e-10, rel_tol=0)),
          f"S109 macro AUROC mismatch: {a} vs {b}")


def _validate_score(out, summary, details):
    """Check the original, unrounded S109 results, including all five registered pairs."""
    check((summary["split"], summary["seed"], summary["resamples"]) == ("A", 42, 2000), "wrong score")
    controls, diffs = {}, {}
    for block in [summary, *details["products"]]:
        name = block.get("product")
        for r in block["quality"]:
            if r["arm"] in ARMS:
                controls[r["dataset"], name, r["arm"]] = r["macro_auroc"]["point"]
        for r in block["pairs"]:
            pair = r["candidate"], r["reference"]
            if pair in PAIRS and r["dataset"] != "equal":
                diffs[(r["dataset"], name, *pair)] = r["macro_auroc"]
    drop = {(r["dataset"], r["removed"], r["candidate"], r["reference"]): r["macro_auroc"]
            for r in details["leave_product"] if (r["candidate"], r["reference"]) in PAIRS}
    n, m = len(diffs), len(drop)
    for table in TABLES:
        for r in out[table]:
            if r["kind"] != "all" or r["cell"] != "total":
                continue
            ds, prod, a, b = r["dataset"], r.get("product"), r["candidate"], r["reference"]
            if table == "leave_product":
                _close(r["point"], drop.pop((ds, r["removed"], a, b)))
                continue
            _close(r["candidate_pp"], controls[ds, prod, a])
            _close(r["reference_pp"], controls[ds, prod, b])
            official = diffs.pop((ds, prod, a, b))
            for k in ("point", "lo", "hi", "valid"):
                _close(r[k], official[k])
    check(not diffs and not drop, "missing rows")
    return dict(score_pairs=n, score_omissions=m)


def _validate_support(items, counts):
    actual = {(r["dataset"], r["product"], r["kind"], r["branch"]): (int(r["n"]), int(r["groups"]))
              for r in counts if r["scope"] == "product" and r["mode"] == "own"
              and r["action"] == "actual" and r["branch"] in ("H", "L")}
    parts = p.bucket([r for r in items if r["role"] == "A"], p.product)
    size = len(actual)
    for (ds, name), part in parts.items():
        for side in ("L", "H"):
            for kind in value.KINDS:
                ids = [r["group_id"] for r in part if r["branch"] == side and p.label(r) == kind]
                check(actual.pop((ds, name, kind, side)) == (len(ids), len(set(ids))), "D109j support drift")
    check(not actual, "extra support")
    return size


def main(path):
    import study as st
    from budget_effects import inputs
    state = st.get(path)
    cfg = state["config"]
    check(cfg == config(state["name"]) and (p.SEED, p.REPS) == (42, 2000), "unregistered design")
    for parent, key in (("S109", "audit"), ("D109j", "summary")):
        meta = st.get(st.path_for(parent, "out/"+key+".json"))
        for tag in cfg["pred"] + (["S109"] if parent == "D109j" else []):
            check(meta["parents"][tag] == state["receipts"][tag], "parent changed")
        for role, digest in state["samples"].items():
            check(meta["samples"][role] == digest, "manifest changed")
        if parent == "S109":
            check(meta["evaluator"] == state["code"]["paired.py"], "paired version changed")
    items = inputs(cfg)
    with st.path_for("D109j", "out/value_counts.csv").open() as f:
        support = _validate_support(items, csv.DictReader(f))
    tables = evaluate(items, stop=st.check_stop)
    checks = _validate_score(tables, st.get(st.path_for("S109", "out/summary.json")),
                             st.get(st.path_for("S109", "out/details.json")))
    out = path.parent/"out"
    out.mkdir()
    for key, records in tables.items():
        json.dumps(records, allow_nan=False)
        with (out/(key+".csv")).open("x") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    st.put(out/"summary.json", dict(split="A", seed=p.SEED, reps=p.REPS, samples=state["samples"],
           parents=state["receipts"], checks=dict(**checks, branch_support=support),
           counts={k: len(v) for k, v in tables.items()}, pairs=PAIRS), new=True)


def export(tag="D124"):
    from reference_tables import Export
    ex = Export(tag)
    info = ex.source(tag, "summary.json")
    check(info["split"] == "A" and info["pairs"] == [list(u) for u in PAIRS], "unexpected rank report")
    for key in TABLES:
        rows = ex.source(tag, key+".csv")
        check(len(rows) == info["counts"][key], "row count")
        ex.add(key, rows)
    ex.end()


if __name__ == "__main__":
    if sys.argv[1] == "export":
        from control import lock
        with lock("timing", shared=True):
            export(*sys.argv[2:])
    else:
        main(Path(sys.argv[1]))
