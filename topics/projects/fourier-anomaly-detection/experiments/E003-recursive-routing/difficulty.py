"""D98: is an alarm disagreement predictable, and which action benefits? A only."""
from __future__ import annotations

import csv
from collections import defaultdict
import math
import os
from pathlib import Path
import sys

import numpy as np

from paired import check, label, write


PAIRS = {
    "LF_UB": ("X_RO_2_FO", "X_OO_8_FO"),
    "LF_SIDE": ("X_RO_2_FO", "A5_side_3"),
    "A192_J": ("A192", "j12_joint"),
    "uniform_A192": ("uniform", "A192"),
    "ag_P61": ("ag", "P61-160510"),
    "resize616_Full": ("resize616", "Full"),
}
CUT = {"PKB_p": 1.255, "PKB_m": 1.255, "ag_r": 1.0}
SIZES = ("normal", "tiny", "other")
ORDERS = {"high": "risk", "flip": "reverse", "low_h": "reverse", "near_h": "near"}
TARGETS = ("anomaly", "disagree", "direction", "gain")
FILES = ["summary.json", "cuts.csv", "ranks.csv", "allocation.csv", "leave_one.csv"]


def config():
    return dict(name="D98", kind="analysis", program="difficulty.py", decision="records/R98.md",
                parents=["D95"], pred=[], samples=["A", "calibration"], outputs=FILES,
                pairs={k: list(v) for k, v in PAIRS.items()}, gates=CUT, orders=ORDERS,
                code=["paired.py", "action_matrix.py", "test_difficulty.py", "DIFFICULTY.md"],
                reserve_bytes=100_000_000)


def top(scores, h):
    """Expected membership in the highest h positions, uniformly breaking ties."""
    check(0 <= h <= len(scores), "quota outside product")
    if not h:
        return np.zeros(len(scores))
    pivot = np.sort(scores)[-h]
    above, tied = scores > pivot, scores == pivot
    return above.astype(float) + tied * ((h - int(above.sum())) / int(tied.sum()))


def plans(cue, x):
    check(cue in CUT and x.ndim == 1 and np.isfinite(x).all(), "invalid cue")
    if cue == "ag_r":
        check(((0 <= x) & (x <= 1)).all(), "invalid percentile")
    high = x >= CUT[cue]
    h = int(high.sum())
    # ag_r is bounded by its cut. Reusing x preserves even the closest ties.
    near = x if cue == "ag_r" else -np.abs(x - CUT[cue])
    ranks = {"risk": x, "reverse": -x, "near": near}
    weights = dict(high=high.astype(float), flip=(~high).astype(float),
                   low_h=top(-x, h), near_h=top(near, h))
    return ranks, weights


def blocks(groups, sizes, conditional):
    """Exchange whole groups, then randomize matching slots within each group."""
    members = defaultdict(list)
    for i, group in enumerate(groups):
        members[group].append(i)
    cells = defaultdict(list)
    for indices in members.values():
        profile = tuple(sorted(sizes[indices])) if conditional else len(indices)
        for i in indices:
            cells[profile, sizes[i] if conditional else None].append(i)
    return [np.array(idx) for idx in cells.values()]


def expected(weights, strata):
    result = np.empty_like(weights, dtype=float)
    for ix in strata:
        result[ix] = weights[ix].mean()
    check(abs(result.sum() - weights.sum()) < 1e-9, "assignment mass")
    return result


def outcome(y, a, b):
    """Independent calibrated calls only. G=1 means that switching corrects an error."""
    check(y.dtype == a.dtype == b.dtype == np.bool_ and y.shape == a.shape == b.shape,
          "outcome expects aligned boolean vectors")
    g = (b == y).astype(np.int8) - (a == y).astype(np.int8)
    check(np.array_equal(g != 0, a != b), "alarm difference")
    return g


def order_counts(score, groups, sizes, g, mask, same_class=False):
    """Count cross-group pairs within one product. Preserve raw ties."""
    y = sizes != "normal"
    targets = ((y, ~y), (g != 0, g == 0), (g > 0, g < 0), (g > 0, g <= 0))
    counts = {}
    for name, (pos, neg) in zip(TARGETS, targets, strict=True):
        a, b = np.flatnonzero(pos & mask), np.flatnonzero(neg & mask)
        valid = groups[a, None] != groups[b]
        if same_class:
            valid &= sizes[a, None] == sizes[b]
        left, right = score[a, None], score[b]
        n, wins, ties = (int(v.sum()) for v in
                         (valid, valid & (left > right), valid & (left == right)))
        counts.update({name+"_pairs": n, name+"_wins": wins, name+"_ties": ties,
                       name+"_products": int(n > 0)})
    return counts


def auc(counts):
    result = {}
    for k in TARGETS:
        n = counts[k+"_pairs"]
        result[k+"_auc"] = ((2*counts[k+"_wins"]+counts[k+"_ties"])/(2*n) if n else None)
    return result


def effects(g, base_ok, groups, same, mask, weights):
    gain, loss, flat = g > 0, g < 0, g == 0
    c = dict(n=int(mask.sum()), groups=len(set(groups[mask])),
             gain_groups=len(set(groups[mask & gain])), loss_groups=len(set(groups[mask & loss])),
             gain=int((mask & gain).sum()), loss=int((mask & loss).sum()),
             tie=int((mask & flat).sum()), both_right=int((mask & flat & base_ok).sum()),
             both_wrong=int((mask & flat & ~base_ok).sum()),
             same_input=int((mask & same).sum()), same_gain=int((mask & same & gain).sum()),
             same_loss=int((mask & same & loss).sum()))
    check(c["n"] == c["gain"] + c["loss"] + c["tie"]
          and c["tie"] == c["both_right"] + c["both_wrong"], "support accounting")
    for name, w in weights.items():
        c[name+"_n"] = float(w[mask].sum())
        c[name+"_gain"] = float(w[mask & gain].sum())
        c[name+"_loss"] = float(w[mask & loss].sum())
        c[name+"_tie"] = float(w[mask & flat].sum())
    c["chosen_same_gain"] = float(weights["chosen"][mask & same & gain].sum())
    c["chosen_same_loss"] = float(weights["chosen"][mask & same & loss].sum())
    return c


def diagnostics(c):
    net = {k+"_net": c[k+"_gain"] - c[k+"_loss"] for k in ("chosen", "blind", "within")}
    return dict(**net, missed=c["gain"] - c["chosen_gain"],
                net_over_blind=net["chosen_net"] - net["blind_net"],
                net_over_within=net["chosen_net"] - net["within_net"],
                relative_to_b=net["chosen_net"] - (c["gain"] - c["loss"]))


def sums(rows):
    # Compact sufficient statistics. Never pool pairs across products.
    return {k: (math.fsum(row[k] for row in rows) if isinstance(v, float)
                else sum(row[k] for row in rows)) for k, v in rows[0].items()}


def one_product(groups, sizes, calls, sets, cues, index):
    """Compute additive cells, including empty product/class cells."""
    check(set(sizes) <= set(SIZES) and len(groups) == len(sizes), "bad classes")
    y = sizes != "normal"
    masks = {s: sizes == s for s in SIZES}
    masks["all"] = np.ones(len(y), bool)
    blind, within = (blocks(groups, sizes, cond) for cond in (False, True))
    ranks, allocation = {}, {}
    for cue, x in cues.items():
        scores, choices = plans(cue, x)
        controls = {k: dict(chosen=w, blind=expected(w, blind), within=expected(w, within))
                    for k, w in choices.items()}
        for pair, (first, second) in PAIRS.items():
            i, j = index[first], index[second]
            a, b = calls[:, i], calls[:, j]
            g = outcome(y, a, b)
            same = sets[:, i] == sets[:, j]
            for size, mask in masks.items():
                for order, score in scores.items():
                    ranks[pair, cue, size, order] = order_counts(score, groups, sizes, g, mask)
                    if size == "all":
                        ranks[pair, cue, "within", order] = order_counts(
                            score, groups, sizes, g, mask, same_class=True)
                for method, w in controls.items():
                    row = effects(g, a == y, groups, same, mask, w)
                    check(abs(row["chosen_n"] - row["within_n"]) < 1e-9, "class mass")
                    allocation[pair, cue, size, method] = row
    return ranks, allocation


def tables(by_product):
    ranks, allocation, leave = [], [], []
    for d, products in by_product.items():
        names = sorted(products)
        check(len(names) >= 2 and "*" not in names, "product coverage")
        keys, choices = products[names[0]]
        for key in keys:
            pair, cue, size, order = key
            cells = [products[name][0][key] for name in names]
            for name, r in zip(names+["*"], cells+[sums(cells)], strict=True):
                ranks.append(dict(dataset=d, product=name, pair=pair, cue=cue, size=size,
                                  order=order, **r, **auc(r)))
        for key in choices:
            pair, cue, size, method = key
            cells = [products[name][1][key] for name in names]
            for name, row in zip(names+["*"], cells+[sums(cells)], strict=True):
                allocation.append(dict(dataset=d, product=name, pair=pair, cue=cue,
                                       size=size, method=method, **row, **diagnostics(row)))
            for omitted in names:
                subset = [products[name] for name in names if name != omitted]
                row = sums([p[1][key] for p in subset])
                order = ORDERS[method]
                extra = {}
                for k in ([size, "within"] if size == "all" else [size]):
                    r = sums([p[0][pair, cue, k, order] for p in subset])
                    prefix = "within_" if k == "within" else ""
                    extra.update({prefix+name: value for name, value in auc(r).items()})
                    extra.update({prefix+t+"_pairs": r[t+"_pairs"] for t in TARGETS})
                leave.append(dict(dataset=d, omitted=omitted, pair=pair, cue=cue, size=size,
                                  method=method, order=order, **row, **diagnostics(row), **extra))
    return dict(ranks=ranks, allocation=allocation, leave_one=leave)


def verify_transitions(allocation, source, index):
    """D95 enumerated ordered pairs in column order. Several D98 pairs reverse it."""
    reference = {}
    for r in source:
        key = (r["dataset"], r["product"], r["size"], r["reference"], r["candidate"])
        check(key not in reference, "duplicate D95 row")
        reference[key] = r
    n = 0
    for r in allocation:
        if r["cue"] != "PKB_p" or r["method"] != "high" or r["size"] == "all":
            continue
        a, b = PAIRS[r["pair"]]
        reverse = index[a] > index[b]
        src = reference.get((r["dataset"], r["product"], r["size"], *sorted((a,b), key=index.get)))
        if not r["n"]:
            check(src is None, "unexpected D95 support")
            continue
        check(src is not None, "missing D95 comparison")
        win, loss = ("lost", "rescued") if reverse else ("rescued", "lost")
        plus, minus = ("loss", "rescue") if reverse else ("rescue", "loss")
        for new, old in (("n","n"), ("gain",win), ("loss",loss), ("both_right","both_right"),
                         ("both_wrong","both_wrong"), ("same_input","same_input"),
                         ("same_gain","same_input_"+plus), ("same_loss","same_input_"+minus)):
            check(r[new] == int(src[old]), "D95 transition mismatch")
        n += 1
    return n


def save(path, records):
    fields = list(dict.fromkeys(k for r in records for k in r))
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main(path):
    import action_matrix as am
    import study as st
    state = st.get(path)
    check(__debug__ and state["config"] == config() and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
          "study contract")
    root, prev, status, _ = st.info("D95")
    check([root.name] == state["parents"] and state["receipts"] == {"D95": status["receipt"]}
          and prev["samples"] == state["samples"] == {k: st.sha(st.manifest(k)) for k in ("A","calibration")}
          and all(prev["code"][k] == state["code"][k] for k in ("action_matrix.py","paired.py")),
          "D95 provenance")
    matrix = st.path_for("D95", "out/matrix.npz")
    baseline = st.path_for("D95", "out/transitions.csv")
    rows, data = am.reload()
    values, signals, sets = (data[k] for k in ("scores", "cues", "sets"))
    check(list(CUT) == am.CUES and values.shape == sets.shape == (len(rows),len(am.ARMS))
          and signals.shape == (len(rows),len(CUT)) and np.isfinite(signals).all()
          and (sets >= 0).all(), "D95 matrix")
    for j, arm in enumerate((am.P, am.M)):
        low = np.isin(data["actions"][:,am.INDEX[arm]], [am.INDEX[am.LF], am.INDEX[am.LL]])
        check(np.array_equal(low, signals[:,j] < CUT[am.CUES[j]]), "original PKB boundary")
    check(((0 <= signals[:,2]) & (signals[:,2] <= 1)).all(), "percentile")
    by_product, cuts = defaultdict(dict), []
    for d, b, ai, ci in am.grouped(rows):
        st.check_stop()
        groups = np.array([rows[k]["group_id"] for k in ai])
        sizes = np.array([label(rows[k]) for k in ai])
        thresholds = am.cut(values[ci])
        calls = values[ai] > thresholds
        metadata = dict(dataset=d, product=b, n=len(ai), groups=len(set(groups)),
                        cal_n=len(ci), cal_groups=len({rows[k]["group_id"] for k in ci}))
        cues = {}
        for j, cue in enumerate(am.CUES):
            cues[cue] = x = signals[ai,j]
            metadata[cue+"_high"] = int((x >= CUT[cue]).sum())
            metadata[cue+"_cal_high"] = int((signals[ci,j] >= CUT[cue]).sum())
        for arm in dict.fromkeys(a for pair in PAIRS.values() for a in pair):
            i = am.INDEX[arm]
            t = thresholds[i]
            cuts.append(dict(**metadata, arm=arm, cut=float(t), cal_tie=int((values[ci,i]==t).sum()),
                             cal_alarm=int((values[ci,i]>t).sum()), alarm=int(calls[:,i].sum())))
        by_product[d][b] = one_product(groups, sizes, calls, sets[ai], cues, am.INDEX)
    result = dict(cuts=cuts, **tables(by_product))
    with baseline.open(newline="") as f:
        checked = verify_transitions(result["allocation"], csv.DictReader(f), am.INDEX)
    out = path.parent/"out"
    out.mkdir()
    for name, table in result.items():
        save(out/(name+".csv"), table)
    summary = dict(split="A", calibration="independent_per_product_arm", parents=state["parents"],
                   receipts=state["receipts"], samples=state["samples"], matrix_sha256=st.sha(matrix),
                   transitions_sha256=st.sha(baseline), transitions_checked=checked,
                   tables={k: len(v) for k,v in result.items()}, pairs=config()["pairs"], gates=CUT,
                   diagnostic_only=True, outputs={p.name: st.sha(p) for p in sorted(out.iterdir())})
    write(out/"summary.json", summary)
    check({p.name for p in out.iterdir()} == set(FILES), "outputs")
    print(summary["tables"], "checked", checked, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
