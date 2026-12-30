"""D6.7 post-hoc alarm counts and ranking within each X batch and product.

K includes both visible defects and normal images called positive. Swapping K
uses the other arm's realized decisions on the evaluation images. This cannot
identify a calibration effect or provide a deployable decision rule.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import inc_stats
from .config import digest
from .inc_account import table
from .inc_score import folds
from .runlog import write_json

ARMS = ("core12.pool", "bank.all")
TARGETS = (10, 5)
DRAWS, SEED = 4000, 42
X_CASES = "7b058a3642e460d7e660c645f6783678aafac07a0ecda7ad1e7a8403446a0910"


def curve(v, n):
    """Expected hits at every K, sharing boundary ties in proportion to labels."""
    scores = np.r_[v, n]
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("empty or nonfinite scores")
    _, group, counts = np.unique(-scores, return_inverse=True, return_counts=True)
    positives = np.bincount(group[:len(v)], minlength=len(counts))
    ends = np.r_[0, np.cumsum(counts)]
    h = np.interp(np.arange(len(scores)+1), ends, np.r_[0, np.cumsum(positives)])
    split = np.ones(len(h), dtype=bool)
    split[ends] = False
    return h, split


def decompose(cc, cb, bc, bb):
    """First index selects ranking, second selects K. Average the two paths."""
    ordering = ((bc-cc) + (bb-cb))/2
    allocation = ((cb-cc) + (bb-bc))/2
    np.testing.assert_allclose(ordering+allocation, bb-cc, atol=1e-12, rtol=0)
    return dict(core_at_core=cc, core_at_bank=cb, bank_at_core=bc,
                bank_at_bank=bb, ordering=ordering, allocation=allocation, delta=bb-cc)


def refit_thresholds(n, g, held, weights):
    """As in inc_stats.refit, hold out every copy of the same product."""
    outside = np.flatnonzero(g != held)
    order = outside[np.argsort(-n[outside], kind="stable")]
    counts = np.cumsum(weights[:, g[order]], axis=1, dtype=np.int32)
    assert (counts[:, -1] > 0).all()
    return {a: n[order[(counts > (counts[:, -1:]*a//100)).argmax(1)]] for a in TARGETS}


def local_counts(v, n, thresholds):
    """v,n are [arm,pair], thresholds are [arm,draw] for one held product."""
    k = [(v[i, :, None] > t).sum(0)+(n[i, :, None] > t).sum(0)
         for i, t in enumerate(thresholds)]
    (hc, tc), (hb, tb) = [curve(x, y) for x, y in zip(v, n)]
    assert not tc[k[0]].any() and not tb[k[1]].any()
    h = (hc[k[0]], hc[k[1]], hb[k[0]], hb[k[1]])
    f = tuple(k[i % 2]-z for i, z in enumerate(h))
    hits, fps = decompose(*h), decompose(*f)
    np.testing.assert_allclose(hits["ordering"], -fps["ordering"], atol=1e-12)
    np.testing.assert_allclose(hits["allocation"]+fps["allocation"], k[1]-k[0], atol=1e-12)
    detail = dict(K_core=int(k[0][0]), K_bank=int(k[1][0]),
                  split_core_at_bank=int(tc[k[1][0]]), split_bank_at_core=int(tb[k[0][0]]))
    return dict(hit=hits, fp=fps), detail


def read_cases(folder):
    file = folder/"cases.csv"
    meta = json.loads((folder/"audit.json").read_bytes())
    if digest(file) != X_CASES or meta["sha"][file.name] != X_CASES or meta["n"] != 360:
        raise ValueError("expected the accepted X few-joined cases")
    data = inc_stats.read(file, [arm+s for arm in ARMS for s in ("", ".r2")])
    first = data[ARMS[0]]
    ids = sorted(first)
    assert len(ids) == 360 and len(data) == 4
    for by in data.values():
        assert by.keys() == first.keys()
        for pid in ids:
            z = by[pid]
            assert all(z[key] == first[pid][key] for key in ("product", "camera", "batch", "bin", "code"))
            v, n = float(z["v"]), float(z["n"])
            assert np.isfinite([v, n]).all() and float(z["D"]) == v-n and float(z["C"]) == (v+n)/2
    products, g = np.unique([first[pid]["product"] for pid in ids], return_inverse=True)
    batches = np.array([first[pid]["batch"] for pid in ids])
    cams = np.array([first[pid]["camera"] for pid in ids])
    assert len(products) == 18 and set(batches) == {"expand_1", "expand_2"}
    for b in set(batches):
        assert (np.bincount(g[batches == b], minlength=18) == 10).all()
    return data, ids, products, g, batches, cams


def appendix(v, n, g, batches, cams, support):
    """Point diagnostics only. The shift uses another batch's labeled normal images."""
    delta = n[1]-n[0]
    shifts = {}
    for key, groups in (("product", g), ("product_camera", list(zip(g, cams)))):
        shift = np.empty(len(g))
        for i, group in enumerate(groups):
            same = np.asarray([x == group for x in groups])
            donors = same & (batches != batches[i])
            assert donors.sum() == (10 if key == "product" else 2)
            shift[i] = delta[donors].mean()
        shifts[key] = shift

    c, d = (v+n)/2, v-n
    values = dict(core=(v[0], n[0]), bank=(v[1], n[1]),
                  core_C_bank_D=(c[0]+d[1]/2, c[0]-d[1]/2),
                  bank_C_core_D=(c[1]+d[0]/2, c[1]-d[0]/2))
    for key, shift in shifts.items():
        values["core_plus_"+key] = (v[0]+shift, n[0]+shift)
        values["bank_minus_"+key] = (v[1]-shift, n[1]-shift)
    rows = []
    for target in TARGETS:
        results = {}
        for b in sorted(set(batches)):
            j = batches == b
            gates = {}
            for name, (x, y) in values.items():
                hit, fp, t = folds(x[j], y[j], g[j], target/100)
                gates[name] = np.array([t[p] for p in g[j]])
                results.setdefault(name, []).append((hit.sum(), fp.sum()))
            med = np.stack([[np.median(y[j & (g != p)]) for p in g[j]] for y in n])
            for i, (name, other) in enumerate((("core", "bank"), ("bank", "core"))):
                threshold = gates[other]-med[1-i]+med[i]
                results.setdefault(name+"_at_centered_"+other, []).append(
                    ((v[i, j] > threshold).sum(), (n[i, j] > threshold).sum()))
        for name, pairs in results.items():
            hit, fp = np.sum(pairs, axis=0)
            rows.append(dict(support=support, target=target, method=name, n=len(g), hit=hit, fp=fp,
                             hit1=pairs[0][0], fp1=pairs[0][1], hit2=pairs[1][0], fp2=pairs[1][1]))
    return rows


def estimate(by, ids, products, g, batches, support, weights):
    v, n = [np.asarray([[float(a[i][key]) for i in ids] for a in by]) for key in ("v", "n")]
    details, totals = [], {}
    for b in sorted(set(batches)):
        chunk = batches == b
        for p, name in enumerate(products):
            j = chunk & (g == p)
            cuts = [refit_thresholds(y[chunk], g[chunk], p, weights) for y in n]
            for a in TARGETS:
                t = np.stack([cut[a] for cut in cuts])
                for i, arm in enumerate(by):
                    for h in np.flatnonzero(j):
                        rec = arm[ids[h]]
                        assert float(rec[f"batch_t{a}"]) == t[i, 0]
                        assert int(rec[f"batch_hit{a}"]) == (v[i, h] > t[i, 0])
                        assert int(rec[f"batch_fp{a}"]) == (n[i, h] > t[i, 0])
                cells, info = local_counts(v[:, j], n[:, j], t)
                row = dict(support=support, target=a, batch=b, product=name, n=int(j.sum()),
                           threshold_core=t[0, 0], threshold_bank=t[1, 0], **info)
                for metric, scores in cells.items():
                    for key, counts in scores.items():
                        row[metric+"_"+key] = counts[0]
                        agg = totals.setdefault((a, metric, key), np.zeros(len(weights)))
                        agg += weights[:, p]*counts
                details.append(row)
    summary = []
    for (a, metric, key), counts in totals.items():
        lo, hi = np.quantile(counts[1:]/len(ids), [.025, .975])
        summary.append(dict(support=support, target=a, metric=metric, term=key, n=len(ids),
                            count=counts[0], rate=counts[0]/len(ids), lo=lo, hi=hi))
    return summary, details, v, n


def check_prior(folder, index, arms, summary, extra):
    """Verify endpoint and paired contrast estimates, including bootstrap intervals."""
    file = folder/f"paired{index}.csv"
    proof = file.with_suffix(".json")
    meta = json.loads(proof.read_bytes())
    assert meta["cases"] == X_CASES and digest(file) == meta["table"]
    assert (meta["seed"], meta["draws"], meta["scorer"]) == (SEED, DRAWS, digest(inc_stats.__file__))
    with file.open(newline="") as fp:
        prior = {(r["arm"], r["reference"], r["metric"]):r for r in csv.DictReader(fp)}
    source = dict(core_at_core=(arms[0], ""), bank_at_bank=(arms[1], ""), delta=(arms[1], arms[0]))
    for z in summary:
        if z["term"] not in source:
            continue
        name, ref = source[z["term"]]
        key = f'batch_{z["metric"]}{z["target"]}'
        old = prior[name, ref, key]
        assert int(old["n"]) == z["n"] and int(old["draws"]) == DRAWS
        np.testing.assert_allclose([z["rate"], z["lo"], z["hi"]],
                                   [float(old[k]) for k in ("contrast", "lo", "hi")], atol=1e-12, rtol=0)
        if not ref:
            direct = next(r for r in extra if r["target"] == z["target"] and
                          r["method"] == ("core" if name == arms[0] else "bank"))
            assert direct[z["metric"]] == z["count"]
    return [file, proof]


def run(folder, out):
    if out.exists():
        raise FileExistsError(out)
    data, ids, products, g, batches, cams = read_cases(folder)
    weights = inc_stats.bootstrap(len(products), DRAWS, SEED)
    sources = [folder/"cases.csv", folder/"audit.json"]
    outputs = {"main.csv":[], "product.csv":[], "appendix.csv":[]}
    for index, suffix in enumerate(("", ".r2"), 1):
        support = f"R{index}"
        arms = [a+suffix for a in ARMS]
        summary, detail, v, n = estimate([data[a] for a in arms], ids, products, g, batches, support, weights)
        extra = appendix(v, n, g, batches, cams, support)
        sources.extend(check_prior(folder, index, arms, summary, extra))
        outputs["main.csv"].extend(summary)
        outputs["product.csv"].extend(detail)
        outputs["appendix.csv"].extend(extra)
    out.mkdir()
    for name, rows in outputs.items():
        table(out/name, rows)
    write_json(out/"audit.json", dict(
        inputs={str(p.resolve()):digest(p) for p in sources}, module=digest(__file__),
        stats=digest(inc_stats.__file__), sha={k:digest(out/k) for k in outputs},
        arms=ARMS, targets=TARGETS, draws=DRAWS, seed=SEED, n=len(ids),
        verified="batch decisions and thresholds, paired endpoint and difference rates and intervals",
        design="Shared product resampling. Refit within batch excluding all copies of held product.",
        units="Counts per 360 pairs. Rates and 95% percentile bounds divide by 360 separately for V and N.",
        cells="ranking_at_Ksource. K is total alarms per batch and product. Boundary ties share proportionally.",
        contrasts="Average ordering and allocation along both swap paths. Positive means bank minus core.",
        limits="Post-hoc. K includes hits and false alarms. Allocation cannot identify a calibration effect.",
        appendix="Point diagnostics only. C and D swaps use both sides. Shifts use bank minus core mean "
                 "normal score in the other batch within product or product and camera. Refit each variant. "
                 "Centered gates swap thresholds after subtracting each arm's other-product normal median "
                 "in the same batch. Suffixes 1 and 2 index expand_1 and expand_2."))
    print({k:len(r) for k, r in outputs.items()}, "paired draws", DRAWS, "seed", SEED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
