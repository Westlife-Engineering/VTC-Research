"""A8 Y discovery only. Paired batch thresholds, fixed two-support coverage strata.

All normals remain in calibration, false alarms and ranking opponent sets.
D, C and rank use the original paired normal for each retained anomaly.
No labels, masks or cross-support comparisons supply input to the model.
"""
import argparse
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from e002 import inc_bank_allocation as allocation, inc_stats
from e002.config import digest
from e002.inc_account import table
from e002.inc_score import folds
from e002.runlog import write_json


CASES = "e1bc212db2643c64b9621cb1daacc0b1b5081a158e16f93be1ef7fafa59365cd"
ARMS = ("core12.pool", "q16.pool", "full.pool", "core12.full", "q16.full", "full.full")
SEGMENTS = {"12_72": (0, 1), "72_576": (1, 2), "12_576": (0, 2)}
DRAWS, SEED = 4000, 42
TARGETS = (10, 5)


def strata(a, b):
    """The two extreme masks are nested within high and low, respectively."""
    x = np.stack([a, b])
    if not np.all((0 <= x) & (x <= 1+1e-12)):
        raise ValueError("invalid coverage")
    high, low = (x >= .9).all(0), (x < .5).all(0)
    return dict(all=np.ones_like(high), both90=high, both100=(abs(x-1) <= 1e-12).all(0),
                exact1=(x == 1).all(0),
                both_low=low, both_zero=(x == 0).all(0), rest=~(high | low))


def read(folder):
    cases = folder/"cases.csv"
    audit, identity = folder/"audit.json", folder/"corner-identity.json"
    meta, checked = (json.loads(p.read_bytes()) for p in (audit, identity))
    assert digest(cases) == CASES == meta["sha"][cases.name] and meta["n"] == 720
    assert checked["passed"] and checked["audit"] == digest(audit)
    assert set(checked["arms"]) == set(ARMS) and checked["keys"] == 8540
    paths = [cases, audit, identity]
    names, split = [], None
    for index, suffix in enumerate(("", ".r2"), 1):
        arms = [a+suffix for a in ARMS]
        names.extend(arms)
        for stem in ("paired", "interaction"):
            path = folder/f"{stem}{index}.csv"
            proof = path.with_suffix(".json")
            paths.extend([path, proof])
            x = json.loads(proof.read_bytes())
            assert x["cases"] == CASES and x["table"] == digest(path)
            assert (x["draws"], x["seed"]) == (DRAWS, SEED)
            if stem == "paired":
                assert set(arms) == set(x["arms"]) == set(x["refs"])
                assert digest(inc_stats.__file__) == x["scorer"]
            else:
                assert x["arms"] == [arms[i] for i in (0, 3, 2, 5)]
                assert x["source"] == digest(audit)
            split = split or x["split_ids"]
            assert split == x["split_ids"]
    batches = {}
    for file, expected in sorted(split.items()):
        path = Path(file)
        assert digest(path) == expected
        paths.append(path)
        for pid in json.loads(path.read_bytes()):
            if pid in batches:
                raise ValueError("duplicate or overlapping batch IDs")
            batches[pid] = path.stem
    data = inc_stats.read(cases, names)
    ids = sorted(batches)
    assert set(data) == set(names) and len(ids) == 720
    first = data[names[0]]
    for name, by in data.items():
        assert by.keys() == batches.keys()
        for pid, r in by.items():
            assert all(r[k] == first[pid][k] for k in ("bin", "code", "camera", "product"))
            assert r["coverage"] == data[name.replace(".full", ".pool")][pid]["coverage"]
            v, n = float(r["v"]), float(r["n"])
            assert np.isfinite([v, n]).all() and v-n == float(r["D"]) and (v+n)/2 == float(r["C"])
            assert int(r["rank"]) == (v > n)
    products, g = np.unique([first[i]["product"] for i in ids], return_inverse=True)
    cams = np.array([first[i]["camera"] for i in ids])
    batch = np.array([batches[i] for i in ids])
    assert len(products) == 18 and len(set(batch)) == 4
    for b in set(batch):
        assert (np.bincount(g[batch == b], minlength=18) == 10).all()
    cov = np.array([[float(data[a][i]["coverage"]) for i in ids] for a in (names[0], names[6])])
    return data, ids, products, g, cams, batch, cov, paths


def coverage_check(folder, ids, cov, inputs):
    """Confirm full coverage by set containment, independently of rounding."""
    items = folder.parents[1]/"dataset/data/items.jsonl"
    manifest = items.with_name("MANIFEST.sha256")
    assert digest(items)+"  items.jsonl" in manifest.read_text().splitlines()
    inputs.extend([items, manifest])
    masks = {}
    with items.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["role"] == "visible":
                pid = row["pair_id"]
                assert pid not in masks
                area = np.asarray(row["coverage"], dtype=float).ravel()
                assert len(area) == 576 and (area >= 0).all() and area.sum() > 0
                masks[pid] = row["view_id"], area
    assert sorted(masks) == ids
    cells = {}
    sources = json.loads((folder/"corner-identity.json").read_bytes())["sources"]
    for file, expected in sources.items():
        path = Path(file)
        if path.parents[2].name != "core01":
            continue
        assert digest(path) == expected
        inputs.append(path)
        with path.open("rb") as stream:
            for line in stream:
                if b'core12.pool' not in line:
                    continue
                row = json.loads(line)
                if (row["arm"], row["kind"], row["role"]) != ("core12.pool", "binary", "visible"):
                    continue
                pid, support = row["pair_id"], row["support"]
                assert support in ("R1", "R2") and (pid, support) not in cells
                assert row["view_id"] == masks[pid][0]
                picked = row["selection"]["query_cells"]
                assert len(picked) == len(set(picked)) == 12 and min(picked) >= 0 and max(picked) < 576
                cells[pid, support] = picked
    assert len(cells) == 2*len(ids)
    records = []
    for j, pid in enumerate(ids):
        _, area = masks[pid]
        nonzero = set(np.flatnonzero(area))
        rec = dict(pair_id=pid, nonzero=len(nonzero))
        for i, support in enumerate(("R1", "R2")):
            picked = cells[pid, support]
            assert area[picked].sum()/area.sum() == cov[i, j]
            missing = len(nonzero.difference(picked))
            assert (missing == 0) == (abs(cov[i, j]-1) <= 1e-12)
            assert (missing == len(nonzero)) == (cov[i, j] == 0)
            rec["unselected_"+support] = missing
            rec["coverage_"+support] = cov[i, j]
        records.append(rec)
    return records


def ratio(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def weighted(values, g, w):
    """One value per observation. Products with no usable V do not contribute."""
    valid = np.isfinite(values)
    size = np.bincount(g[valid], minlength=w.shape[1])
    sums = np.bincount(g[valid], values[valid], minlength=w.shape[1])
    return ratio(w@sums, w@size), ratio(sums, size)


def wins(v, n, g, cam):
    """Per-V half-tie win rates against every N product and own product-camera."""
    k = g.max()+1
    comparisons = (v[:, None] > n) + .5*(v[:, None] == n)
    by_product = np.stack([comparisons[:, g == p].mean(1) for p in range(k)], axis=1)
    same = (g[:, None] == g) & (cam[:, None] == cam)
    return by_product, (comparisons*same).sum(1)/same.sum(1)


def ranking(mask, grid, same, g, cam, w):
    """Each bootstrap copy repeats both V and N for the pooled AUROC."""
    k = w.shape[1]
    blocks = np.zeros((k, k))
    camera = np.full(k, np.nan)
    for p in range(k):
        j = mask & (g == p)
        blocks[p] = grid[j].sum(0)
        if j.any():
            camera[p] = np.mean([same[j & (cam == c)].mean() for c in np.unique(cam[j])])
    size = np.bincount(g[mask], minlength=k)
    mix = w*np.bincount(g, minlength=k)
    out = {}
    out["auc"] = (ratio(((w@blocks)*mix).sum(1), (w@size)*mix.sum(1)),
                  ratio(blocks@mix[0], size*mix[0].sum()))
    out["within_auc"] = weighted(ratio(np.diag(blocks), size), np.arange(k), w)
    out["camera_auc"] = weighted(camera, np.arange(k), w)
    out["within_win"] = weighted(grid[mask, g[mask]], g[mask], w)
    out["camera_win"] = weighted(same[mask], g[mask], w)
    return out


def decisions(v, n, g, batch, masks, w):
    """Refit on all N for every draw. Filter V only after fixing the threshold."""
    point, thresholds, totals = {}, {}, {}
    for target in TARGETS:
        for name in ("hit", "fp", "t"):
            point[name+str(target)] = np.empty(len(g), dtype=float if name == "t" else int)
    for b in sorted(set(batch)):
        part = batch == b
        for p in range(w.shape[1]):
            j = part & (g == p)
            cut = allocation.refit_thresholds(n[part], g[part], p, w)
            thresholds[b, p] = cut[10]
            for target, t in cut.items():
                point[f"t{target}"][j] = t[0]
                for kind, values in (("fp", n), ("hit", v)):
                    key = kind+str(target)
                    positive = values[j, None] > t
                    point[key][j] = positive[:, 0]
                    for label, mask in masks.items():
                        if kind == "fp" and label != "all":
                            continue
                        counts = totals.setdefault((label, key), np.zeros(len(w)))
                        counts += w[:, p]*positive[mask[j]].sum(0)
        for target in TARGETS:
            hit, fp, t = folds(v[part], n[part], g[part], target/100)
            for kind, values in (("hit", hit), ("fp", fp), ("t", [t[p] for p in g[part]])):
                np.testing.assert_array_equal(point[kind+str(target)][part], values)
    rates = {}
    for (label, key), count in totals.items():
        j = masks[label]
        rate = ratio(count, w@np.bincount(g[j], minlength=w.shape[1]))
        raw, per = weighted(point[key][j], g[j], w)
        np.testing.assert_allclose(rate[0], raw[0], atol=1e-12)
        rates[label, "batch_"+key] = (rate, per)
    return point, thresholds, rates


def effects():
    """Q contrasts at each support length, interactions, then support contrasts."""
    unit = np.eye(6, dtype=int)
    for a, row in zip(ARMS, unit):
        yield a, row
    for stage, (i, j) in SEGMENTS.items():
        short, long = unit[j]-unit[i], unit[j+3]-unit[i+3]
        yield "pool_"+stage, short
        yield "full_"+stage, long
        yield "QR_"+stage, long-short
    for i, q in enumerate((12, 72, 576)):
        yield f"R_{q}", unit[i+3]-unit[i]


def combine(coef, arrays):
    # Skip absent terms explicitly so that unrelated NaNs cannot contaminate a sum.
    return sum(x*z for x, z in zip(coef, arrays) if x)


def summarize(x):
    lo, hi = np.nanquantile(x[1:], [.025, .975])
    return dict(value=x[0], lo=lo, hi=hi, draws=np.isfinite(x[1:]).sum())


def checks(folder, index, names, samples):
    """Check all reported base and ordered paired contrasts and the original QR."""
    checked = 0
    for stem in ("paired", "interaction"):
        with (folder/f"{stem}{index}.csv").open(newline="") as fp:
            rows = list(csv.DictReader(fp))
        for metric, values in samples.items():
            old = [r for r in rows if r["metric"] == metric]
            if stem == "paired":
                assert {(r["arm"], r["reference"]) for r in old} == {
                    (a, b) for a in names for b in ["", *names] if a != b}
                assert len(old) == 36
            else:
                old = [r for r in old if r["contrast"] == "QR"]
                assert len(old) == 1
            for r in old:
                if stem == "paired":
                    x = values[names.index(r["arm"])]
                    np.testing.assert_allclose(x[0], float(r["value"]), rtol=0, atol=1e-12)
                    if r["reference"]:
                        x = x-values[names.index(r["reference"])]
                    col = "contrast"
                else:
                    x = combine(dict(effects())["QR_12_576"], values)
                    col = "value"
                assert int(r["n"]) == 720 and int(r["draws"]) == DRAWS
                ci = summarize(x)
                np.testing.assert_allclose([ci["value"], ci["lo"], ci["hi"]],
                                           [float(r[k]) for k in (col, "lo", "hi")], atol=1e-12, rtol=0)
                checked += 1
    return checked


def transition_matrix(scores, i, j):
    """Count paired short and long changes in order (-1, 0, +1)."""
    short = scores[j]-scores[i]
    long = scores[3+j]-scores[3+i]
    counts = np.bincount(3*(short+1)+long+1, minlength=9).reshape(3, 3)
    assert counts.sum() == scores.shape[1]
    assert sum((b-a)*counts[a, b] for a, b in np.ndindex(3, 3)) == (long-short).sum()
    return counts


def transitions(output, support, masks, points):
    for key in ("hit10", "fp10", "hit5", "fp5", "rank", "V_binary", "N_binary",
                "V_type", "V_location", "type_rank1", "location_rank1", "V_joint"):
        values = np.stack([p[key] for p in points])
        assert np.all(np.isfinite(values) == np.isfinite(values[0]))
        valid = np.isfinite(values[0])
        for label, mask in masks.items():
            if label != "all" and (key.startswith("fp") or key.startswith("N_")):
                continue
            scores = values[:, mask & valid].astype(int)
            assert np.isin(scores, [0, 1]).all()
            header = dict(support=support, stratum=label, metric=key, n=scores.shape[1])
            for segment, (i, j) in SEGMENTS.items():
                counts = transition_matrix(scores, i, j)
                for a, b in np.ndindex(3, 3):
                    output["transitions"].append(dict(**header, segment=segment,
                        pool_change=a-1, full_change=b-1, count=counts[a, b]))
            for i, j in np.ndindex(6, 6):
                if i >= j:
                    continue
                delta = scores[j]-scores[i]
                output["flips"].append(dict(**header, before=ARMS[i], after=ARMS[j],
                    zero_to_one=(delta == 1).sum(), one_to_zero=(delta == -1).sum(),
                    both_zero=((scores[i] == 0) & (scores[j] == 0)).sum(),
                    both_one=((scores[i] == 1) & (scores[j] == 1)).sum()))


def alarm_allocation(output, support, v, n, gates, g, batch, w, hits):
    """Only the full cohort. K must include every V and every N, by product and batch."""
    for stage, (i, j) in SEGMENTS.items():
        terms = {}
        for offset, ref in ((0, "pool"), (3, "full")):
            a, b = i+offset, j+offset
            terms[ref] = {key: np.zeros(len(w)) for key in ("ordering", "allocation")}
            for product in range(w.shape[1]):
                for block in sorted(set(batch)):
                    cells = (batch == block) & (g == product)
                    t = np.stack([gates[k][block, product] for k in (a, b)])
                    local, _ = allocation.local_counts(v[[a, b]][:, cells], n[[a, b]][:, cells], t)
                    for key, count in terms[ref].items():
                        count += w[:, product]*local["hit"][key]/len(g)
            np.testing.assert_allclose(sum(terms[ref].values()), hits[b]-hits[a], atol=1e-12, rtol=0)
        terms["QR"] = {key: terms["full"][key]-terms["pool"][key] for key in terms["pool"]}
        for ref, values in terms.items():
            for key, x in dict(**values, total=sum(values.values())).items():
                output["allocation"].append(dict(support=support, effect=ref+"_"+stage,
                    term=key, n=len(g), count=round(x[0]*len(g), 10), **summarize(x)))


def estimate(folder, output, index, data, ids, products, g, cam, batch, cov, masks, w):
    support = "R"+str(index)
    names = [a+("" if index == 1 else ".r2") for a in ARMS]
    v, n = [np.array([[float(data[a][pid][k]) for pid in ids] for a in names]) for k in ("v", "n")]
    stats, points, gates = {}, [], []
    for i, name in enumerate(names):
        point, cut, rates = decisions(v[i], n[i], g, batch, masks, w)
        points.append(point)
        gates.append(cut)
        grid, same = wins(v[i], n[i], g, cam)
        for key in ("rank", "V_binary", "N_binary", "V_type", "V_location",
                    "type_rank1", "location_rank1", "V_joint"):
            point[key] = np.array([float(data[name][pid][key] or "nan") for pid in ids])
        for j, pid in enumerate(ids):
            output["cases"].append(dict(support=support, arm=ARMS[i], pair_id=pid, batch=batch[j],
                product=products[g[j]], camera=cam[j], coverage12_R1=cov[0, j], coverage12_R2=cov[1, j],
                v=v[i, j], n=n[i, j], within_win=grid[j, g[j]], camera_win=same[j],
                **{k: point[k][j] for k in ("hit10", "fp10", "t10", "hit5", "fp5", "t5")}))
        for label, mask in masks.items():
            metrics = ranking(mask, grid, same, g, cam, w)
            for key, values in (("rank", point["rank"]), ("D", v[i]-n[i]), ("C", (v[i]+n[i])/2)):
                metrics[key] = weighted(values[mask], g[mask], w)
            metrics.update({key: pair for (l, key), pair in rates.items() if l == label})
            for metric, (draw, group) in metrics.items():
                stats.setdefault((label, metric), []).append((draw, group))
        for p, product in enumerate(products):
            # Descriptive same-pool ROC point. Never used to set the main held-out gate.
            j = g == p
            fourth, fifth = np.sort(n[i, j])[::-1][3:5]
            t = (fourth+fifth)/2
            output["matched_fp"].append(dict(support=support, arm=ARMS[i], product=product,
                n=j.sum(), t=t, hits=(v[i, j] > t).sum(), fp=(n[i, j] > t).sum(), tied=fourth == fifth))
    samples = {}
    for (label, metric), values in stats.items():
        draws, groups = zip(*values)
        if label == "all" and metric not in ("camera_win", "within_win"):
            samples[metric] = draws
        counts = np.bincount(g[masks[label]], minlength=len(products))
        for effect, coef in effects():
            x, y = combine(coef, draws), combine(coef, groups)
            header = dict(support=support, stratum=label, effect=effect, metric=metric)
            output["effects"].append(dict(**header, n=counts.sum(), **summarize(x),
                products=np.isfinite(y).sum(), positive=(y > 1e-12).sum(), negative=(y < -1e-12).sum()))
            for p, product in enumerate(products):
                output["product"].append(dict(**header, product=product, n=counts[p],
                                              value=y[p] if counts[p] else ""))
    transitions(output, support, masks, points)
    alarm_allocation(output, support, v, n, gates, g, batch, w, samples["batch_hit10"])
    return checks(folder, index, names, samples)


def run(folder, out):
    if out.exists():
        raise FileExistsError(out)
    data, ids, products, g, cam, batch, cov, inputs = read(folder)
    masks = strata(*cov)
    sizes = {label: int(mask.sum()) for label, mask in masks.items()}
    w = inc_stats.bootstrap(len(products), DRAWS, SEED)
    output = {name: [] for name in ("cases", "effects", "product", "transitions", "flips",
                                    "matched_fp", "allocation")}
    output["coverage"] = coverage_check(folder, ids, cov, inputs)
    checked = [estimate(folder, output, i, data, ids, products, g, cam, batch, cov, masks, w)
               for i in (1, 2)]
    assert sizes["both90"] == 263 and sizes["both_zero"] == 75
    out.mkdir()
    for name, rows in output.items():
        table(out/(name+".csv"), rows)
    write_json(out/"audit.json", dict(
        command=shlex.join([sys.executable, "-B", "-m", "e002.inc_corner_strata",
                            "--folder", str(folder.resolve()), "--out", str(out.resolve())]),
        python=sys.version, numpy=np.__version__, inputs={str(p.resolve()): digest(p) for p in inputs},
        source={Path(p).name: digest(p) for p in (__file__, inc_stats.__file__, allocation.__file__,
                Path(inc_stats.__file__).with_name("inc_score.py"))},
        sha={name+".csv": digest(out/(name+".csv")) for name in output},
        rows={name: len(rows) for name, rows in output.items()}, checked_per_support=checked,
        draws=DRAWS, seed=SEED, products=products.tolist(), n=sizes,
        scope="Post-hoc A8 on Y, shared products and supports. No model calls or new data.",
        design="Paired product bootstrap, percentile 95%. Refit batch cut using all other-product "
               "normals with multiplicity, holding out all copies. Strict score > descending "
               "floor(target*n/100)+1 normal. hit10/fp10 and hit5/fp5 in cases, flips and transitions "
               "are these batch decisions. Inputs' pooled hit/fp fields are never used.",
        checked="All endpoint and ordered paired estimates and original QR, including intervals, for "
                "batch hit and fp at 10 and 5, auc, within_auc, camera_auc, D, C and rank.",
        coverage="Compare 576 area cells with each verified core12.pool binary selection. "
                 "Every covered cell at full coverage and none at zero confirmed by set membership.",
        masks="Only V filtered. Both supports' 12-cell coverage >=.9, abs(x-1)<=1e-12, exact1 ==1, <.5 or ==0. "
              "rest excludes both90 and both_low. both100 and both_zero are nested subsets. "
              "All N kept for FPs, thresholds and AUC. D/C and rank pair each retained V with its own N.",
        weights="auc crosses selected V with all N, within_win and camera_win average V win rates "
                "against all same-product or same-product-camera N. within_auc equally weights "
                "nonempty V products. camera_auc averages nonempty cameras then nonempty products. "
                "Ties half except strict paired rank. Product rows condition on V product, auc still "
                "uses all N. Blank rows have no V. Missing draws have no eligible V.",
        units="Rates per eligible V or all N. D and C in score units. Arms omit the R2 suffix. "
              "pool/full denote 16/576 support. Segment i_j means query j minus i. "
              "QR is full change minus pool change, R is full minus pool at fixed query. "
              "Positive/negative product counts apply to signed values, not desirability.",
        transitions="Each axis is after minus before at fixed support length. Counts include ties. "
                    "FP is a false alarm, N_binary is correct. Other binary entries indicate success. "
                    "Strict choice scores and rank1 use only eligible questions. Flips also include cross-arm pairs.",
        matched_fp="Descriptive only. Strictly above midpoint of fourth and fifth largest N in each product "
                   "and arm across all batches. Report actual FP and any boundary tie.",
        allocation="All 720 only. Within each product and batch K is realized V+N positive count. "
                   "Exchange ranking and K in both orders, average paths. Fractional boundary ties. "
                   "Ordering plus allocation reproduces the batch-hit difference on each draw. "
                   "K is post-hoc and contains true positives. Allocation is not a causal calibration term."))
    print(sizes, checked, {name: len(rows) for name, rows in output.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
