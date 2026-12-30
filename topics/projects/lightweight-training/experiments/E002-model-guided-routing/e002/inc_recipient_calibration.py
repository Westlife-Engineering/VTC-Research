"""C5. Test threshold explanations using the already exposed C1 endpoints only."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from .config import EXP, digest
from .inc_account import table
from .inc_cascade import X_MANIFEST
from .inc_fuse import read, require, sha
from .inc_fuse_stats import SUPPORTS, bootstrap
from .inc_recipient_stats import DRAWS, FLAGS, MODELS, REGIONS, SEED, index
from .inc_restore_input import X_GRAPH
from .runlog import write_json

ARMS = ("x", "r", "b", "d")
PAIRS = (("b", "x"), ("r", "x"), ("b", "r"), ("b", "d"))
TARGETS = (10, 5)
BATCHES = {"expand_1": 176, "expand_2": 175}


def refit(scores, normals, groups, batches, weights):
    """Return original alarm bits and all draw totals, columns V,N.

    For descending training scores and cutoff at index floor(n*p), strict
    exceedance is equivalent to at most floor(n*p) training values >= score.
    Count by product once, then refit by weighted counts. This includes ties,
    excludes ALL copies of the held product and keeps both x columns as-is.
    """
    n, k = len(groups), weights.shape[1]
    require(scores.shape == (n, 2) and normals.shape in ((n, 1), (n, 2))
            and np.isfinite(scores).all() and np.isfinite(normals).all()
            and np.all(weights[0] == 1), "refit inputs")
    points = {t: np.zeros((n, 2), dtype=int) for t in TARGETS}
    totals = {t: np.zeros((len(weights), 2)) for t in TARGETS}
    folds = []
    # Integer counts in double precision. One batch at a time bounds memory.
    w = weights.astype(float)
    for batch in sorted(set(batches)):
        idx = np.flatnonzero(batches == batch)
        g, test, train = groups[idx], scores[idx], normals[idx]
        require(len(set(g)) == k, "each batch must cover every product")
        ge = np.zeros((k, len(idx), 2))
        sizes = np.zeros((k, len(idx)))
        for j in range(k):
            held = g == j
            values = np.sort(train[held].ravel())
            ge[j, ~held] = len(values) - np.searchsorted(values, test[~held], side="left")
            sizes[j, ~held] = len(values)
            other = np.sort(train[~held].ravel())[::-1]
            for t in TARGETS:
                at = len(other)*t//100
                cut = other[at]
                points[t][idx[held]] = test[held] > cut
                folds.append(dict(batch=batch, group=j, target=t, held=int(held.sum()),
                                  train_n=len(other), allowed=at, threshold=cut,
                                  train_fp=int((other > cut).sum()), train_ties=int((other == cut).sum())))
        size = w @ sizes
        require(np.all(size > 0), "empty reference fold")
        held_weights = w[:, g]
        for side in range(2):
            counts = w @ np.ascontiguousarray(ge[:, :, side])
            for t in TARGETS:
                alarm = counts <= np.floor(size*t/100)
                require(np.array_equal(alarm[0], points[t][idx, side]), "threshold replay")
                totals[t][:, side] += np.einsum("ij,ij->i", held_weights, alarm)
    return points, totals, folds


def auc(scores, cameras):
    """All V by N comparisons in one product, then all within-camera cells."""
    diff = scores[:, 0, None] - scores[None, :, 1]
    wins = (diff > 0) + .5*(diff == 0)
    same = cameras[:, None] == cameras[None, :]
    return wins.mean(), wins[same].mean()


def transitions(tabs, bits, meta):
    for y, a in PAIRS:
        for rule, before in bits[a].items():
            after = bits[y][rule]
            for metric in before:
                u, v = before[metric], after[metric]
                tabs["changes"].append(dict(meta, contrast=y+"-"+a, rule=rule, metric=metric,
                    n=len(u), before=int(u.sum()), after=int(v.sum()), added=int((v > u).sum()),
                    lost=int((v < u).sum())))


def endpoints(tabs, pairs, ids, data, products, groups, weights, model, support):
    """Each series stores original estimate, bootstrap draws, then product means."""
    batches = np.array([pairs[i]["batch"] for i in ids])
    cameras = np.array([pairs[i]["camera"] for i in ids])
    sizes = np.bincount(groups)
    den = weights @ sizes
    common = np.array([[data[i, model, support, r, "x"][1] for r in REGIONS] for i in ids])
    results = {}
    for region in REGIONS:
        meta = dict(model=model, support=support, term=region.upper())
        bits = defaultdict(dict)
        for arm in ARMS:
            info = dict(meta, arm=arm)
            cases = np.array([data[i, model, support, region, arm] for i in ids])
            scores = cases[:, :2]
            block = {}
            results[arm, region] = block
            events = bits[arm]

            def event(rule, metric, z, totals=None):
                events.setdefault(rule, {})[metric] = z
                sums = np.bincount(groups, weights=z)
                counts = weights @ sums if totals is None else totals
                require(counts[0] == z.sum(), "event replay")
                block[rule, metric] = np.r_[counts/den, sums/sizes]

            event("score", "rank", scores[:, 0] > scores[:, 1])
            per_product = np.array([auc(scores[groups == j], cameras[groups == j])
                                    for j in range(len(products))])
            for j, metric in enumerate(("within_auc", "camera_auc")):
                values = per_product[:, j]
                block["score", metric] = np.r_[(weights @ values)/len(products), values]
            event("raw", "hit", cases[:, 2])
            event("raw", "fp", cases[:, 3])
            event("raw", "N_correct", 1-cases[:, 3]-cases[:, 5])
            for policy, training in (("common", common), ("endpoint", scores[:, 1:2])):
                points, totals, folds = refit(scores, training, groups, batches, weights)
                for row in folds:
                    prod = products[row.pop("group")]
                    tabs["thresholds"].append(dict(info, product=prod, rule=policy+str(row["target"]), **row))
                for t in TARGETS:
                    for j, metric in enumerate(("hit", "fp")):
                        event(policy+str(t), metric, points[t][:, j], totals[t][:, j])
            for rule in events:
                if rule != "score":
                    block[rule, "sep"] = block[rule, "hit"] - block[rule, "fp"]
            for t in TARGETS:
                c, e = "common"+str(t), "endpoint"+str(t)
                for left, right in (("raw", c), ("raw", e), (c, e)):
                    for metric in ("hit", "fp", "sep"):
                        block[left+"-"+right, metric] = block[left, metric]-block[right, metric]
            for j, pid in enumerate(ids):
                flags = {key: int(cases[j, col]) for col, key in enumerate(FLAGS, 2)}
                alarms = {rule+"_"+key: int(z[j]) for rule, dd in events.items() for key, z in dd.items()}
                tabs["examples"].append(dict(info, pair_id=pid, **pairs[pid], v=scores[j, 0], n=scores[j, 1],
                                             **flags, **alarms))
        transitions(tabs, bits, meta)
    return results


def summarize(pairs, data, draws=DRAWS):
    ids = sorted(pairs)
    products = sorted({p["product"] for p in pairs.values()})
    groups = np.array([products.index(pairs[i]["product"]) for i in ids])
    sizes = np.bincount(groups)
    weights = bootstrap(len(products), draws, SEED)
    tabs = defaultdict(list)
    for s in SUPPORTS:
        blocks = {m: endpoints(tabs, pairs, ids, data, products, groups, weights, m, s) for m in MODELS}
        for rule, metric in blocks["ad"]["x", "t"]:
            cols = {m: {a: np.array([blocks[m][a, r][rule, metric] for r in REGIONS]) for a in ARMS}
                    for m in MODELS}
            cols["ad-qwen"] = {a: cols["ad"][a]-cols["qwen"][a] for a in ARMS}
            for m, values in cols.items():
                values.update({y+"-"+a: values[y]-values[a] for y, a in PAIRS})
                for contrast, (t, p) in values.items():
                    for term, z in (("T", t), ("P", p), ("E", t-p)):
                        key = dict(model=m, support=s, contrast=contrast, term=term, rule=rule, metric=metric)
                        lo, hi = np.quantile(z[1:draws+1], [.025, .975])
                        tabs["main"].append(dict(key, n=len(ids), products=len(products), draws=draws,
                                                 value=z[0], lo=lo, hi=hi))
                        for label, size, point in zip(products, sizes, z[draws+1:], strict=True):
                            tabs["product"].append(dict(key, product=label, n=size, value=point))
    return tabs


def rows(raw):
    reader = csv.DictReader(raw.decode().splitlines(), strict=True)
    require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), "duplicate header")
    return reader


def load(root, proof):
    source, prior = (root/"summary"/name for name in ("recipient", "recipient-stats"))
    meta = json.loads(read(source/"audit.json", proof))
    raw = read(source/"cases.csv", proof)
    audit = json.loads(read(prior/"audit.json", proof))
    old = read(prior/"main.csv", proof)
    require(all(z["root"] == str(root) and z["manifest"] == X_MANIFEST and z["n"] == X_GRAPH["pairs"]
                for z in (meta, audit)) and meta["stage"] == "recipient01" and audit["draws"] == DRAWS
            and audit["seed"] == SEED and sha(raw) == meta["sha"]["cases.csv"]
            and sha(old) == audit["sha"]["main.csv"]
            and audit["inputs"] == {str(source/name): proof[str(source/name)] for name in ("audit.json", "cases.csv")},
            "C1 provenance")
    pairs, data = index(rows(raw))
    require(len(pairs) == meta["n"] and len({p["product"] for p in pairs.values()}) == X_GRAPH["products"]
            and Counter(p["batch"] for p in pairs.values()) == BATCHES, "C1 cohort")
    return pairs, data, rows(old)


def replay(main, prior):
    """Reproduce the original raw estimates and intervals, including reverse r-b."""
    fields = ("model", "support", "contrast", "term", "metric")
    old = {}
    for r in prior:
        if r["stratum"] != "all":
            continue
        key = tuple(r[k] for k in fields)
        require(key not in old, "duplicate C1 estimate")
        old[key] = np.array([float(r[k]) for k in ("value", "lo", "hi")])
    count = 0
    for r in main:
        if r["rule"] != "raw" and r["metric"] != "rank":
            continue
        if r["model"] == "ad-qwen" and r["metric"] == "N_correct":
            continue
        key = dict(r, metric={"hit": "V_yes", "fp": "N_yes", "sep": "yes_sep"}.get(r["metric"], r["metric"]))
        reverse = r["contrast"] == "b-r"
        if reverse:
            key["contrast"] = "r-b"
        expected = old[tuple(key[k] for k in fields)]
        if reverse:
            expected = -expected[[0, 2, 1]]
        require(np.allclose(expected, [r["value"], r["lo"], r["hi"]], atol=1e-12, rtol=0), f"C1 replay {key}")
        count += 1
    return count


def run(root, out):
    require(__debug__ and out == root/"summary/recipient-calibration" and not out.exists(), "fresh C5 output only")
    proof = {}
    pairs, data, old = load(root, proof)
    tabs = summarize(pairs, data)
    checked = replay(tabs["main"], old)
    require(all(digest(p) == h for p, h in proof.items()), "input changed")
    out.mkdir()
    for name, lines in tabs.items():
        table(out/(name+".csv"), lines)
    modules = ("inc_recipient_calibration", "inc_recipient_stats", "inc_restore_input", "inc_cascade",
               "inc_fuse", "inc_fuse_stats", "inc_account", "config", "runlog")
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), root=str(root), inputs=proof,
        manifest=X_MANIFEST, n=len(pairs), batches=BATCHES, draws=DRAWS, seed=SEED, numpy=np.__version__,
        modules={k: digest(EXP/"e002"/(k+".py")) for k in modules}, c1_replayed=checked,
        sha={k+".csv": digest(out/(k+".csv")) for k in tabs},
        scope="C5 exploratory readout on exposed C1 X pairs. Label-derived regions. No new answers. "
              "Endpoint thresholds are diagnostics only and cannot be used for inference.",
        rules="Raw hit and fp count V and N first-answer Yes. Invalid is wrong for N_correct. "
              "common pools both x normal scores per pair from T and P. endpoint uses only that "
              "arm/region's normal scores. Fit separately by batch, support and model, leaving out "
              "all copies of the test product. At target t percent exceed the descending score at "
              "zero-based index floor(t*n/100) strictly. Thresholds give original folds only. "
              "Rule differences and arm contrasts are left minus right. E=T-P. sep=hit-fp.",
        inference="All rates are fractions. Product bootstrap with >=2 distinct products, identical "
                  "draws and refitted thresholds across comparisons. Percentile 95% intervals. "
                  "Pool held-out decisions by pair. Product rows use original folds. Rank is strict "
                  "paired V>N. AUC uses half ties and equal product weights, pooling both batches. "
                  "within_auc includes all V,N comparisons per product. camera_auc pools all same-camera "
                  "comparisons within each product before averaging products. No selection gate.",
        trace="Examples join thresholds by model/support/term/arm/batch/product/rule. Changes compare "
              "each arm to its reference in the same rule, with added and lost positive events. "
              "For fp, added is harm and lost is relief. Inspect N_correct for invalid first tokens."))
    print(out, {k: len(v) for k, v in tabs.items()}, "C1 replay", checked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve())
