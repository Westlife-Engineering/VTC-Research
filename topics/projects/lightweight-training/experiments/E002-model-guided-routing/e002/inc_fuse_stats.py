"""F3 paired product bootstrap for accepted inc_fuse output (CPU, NumPy only).

python -B -m e002.inc_fuse_stats --fuse FUSE --arms late24.pool q16.pool \
    --refs q16.pool --draws 4000 --out NEW
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_fuse as f

SUPPORTS = ("R1", "R2")
METRICS = tuple(event + str(t) for t in f.TARGETS for event in ("hit", "fp"))


def bootstrap(k, draws, seed):
    # Same draw stream as inc_stats.bootstrap without importing torch.
    f.require(k >= 2 and draws > 0, "need products and positive draw count")
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(k, np.ones(k)/k, size=draws)
    while (bad := (weights > 0).sum(1) < 2).any():
        weights[bad] = rng.multinomial(k, np.ones(k)/k, size=int(bad.sum()))
    return np.vstack((np.ones(k, dtype=np.int64), weights))


def load(folder, arms, hashes):
    meta = json.loads(f.read(folder/"audit.json", hashes))
    f.require(meta["feature"] == f.FEATURE and tuple(meta["targets"]) == f.TARGETS, "F3 protocol")
    f.require(set(arms) <= set(meta["arms"]), "unknown arm in selection")

    def selected(name):
        data = f.read(folder/name, hashes)
        f.require(f.sha(data) == meta["sha"][name], f"hash mismatch {name}")
        for r in csv.DictReader(data.decode().splitlines()):
            if r["arm"] in arms and r["feature"] == f.FEATURE and r["method"] in ("m", "z"):
                key = r["arm"], r["policy"], r["method"], r["support"]
                f.require(key[1] in ("batch", "parent") and key[-1] in SUPPORTS, "invalid group")
                yield key, r

    cases, folds = defaultdict(dict), defaultdict(dict)
    pairs, support_views, margins, strengths = {}, {}, {}, {}
    for key, r in selected("cases.csv"):
        pid = r["pair_id"]
        f.require(pid and pid not in cases[key], f"duplicate case {key} {pid}")
        info = tuple(r[k] for k in ("batch", "product", "camera", "code", "bin"))
        f.require(pairs.setdefault(pid, info) == info, f"pair mismatch {pid}")
        for index, join, fields in (
            (support_views, (pid, key[-1]), ("support_view",)),
            (margins, (pid, key[-1], key[0]), ("margin_v", "margin_n")),
            (strengths, (pid, key[-1]), ("strength_v", "strength_n")),
        ):
            vals = tuple(r.get(k, "") for k in fields)
            f.require(index.setdefault(join, vals) == vals, f"input mismatch {fields} {join}")
        cases[key][pid] = r
    for key, r in selected("folds.csv"):
        loc = r["batch"], r["product"]
        f.require(loc not in folds[key], f"duplicate fold {key} {loc}")
        f.require(r["ref_support"] == (key[-1] if key[1] == "batch" else "R1"), "donor support")
        folds[key][loc] = r
    f.require(len(pairs) == meta["pairs"] and Counter(v[0] for v in pairs.values()) == meta["batches"],
              "cohort mismatch")
    return pairs, cases, folds


def repeated_donors(weights, product, held, pool):
    """Group draws by calibration size to expand integer multiplicities without padding."""
    active = np.flatnonzero(weights[:, held])
    copies = weights[np.ix_(active, product[pool])]
    sizes = copies.sum(1)
    f.require(np.all(sizes > 0), "empty calibration")
    for size in np.unique(sizes):
        idx = np.flatnonzero(sizes == size)
        ids = np.repeat(np.tile(pool, len(idx)), copies[idx].ravel())
        yield active[idx], ids.reshape(len(idx), size)


def decisions(rows, folds, product, weights, method, policy):
    """Return draw × pair × event flags. Row zero must reproduce every accepted decision."""
    n = len(rows)
    fields = ("margin", "strength") if method == "z" else ("margin",)
    x = np.array([[[float(r[k+"_"+side]) for k in fields] for side in ("v", "n")] for r in rows])
    f.require(np.isfinite(x).all(), "nonfinite inputs")
    expected = np.array([[float(r[k]) for k in ("v", "n", "t10", "t5")] for r in rows])
    frozen = policy == "parent"
    alarms = np.zeros((1 if frozen else len(weights), n, len(METRICS)), dtype=bool)
    valid = np.ones(len(weights), dtype=bool)
    batch = np.array([r["batch"] for r in rows])
    for label in np.unique(batch):
        for k in range(weights.shape[1]):
            held = np.flatnonzero((batch == label) & (product == k))
            pool = np.flatnonzero((batch == label) & (product != k))
            f.require(len(held), "absent batch product")
            first = rows[held[0]]
            fold = folds[label, first["product"]]
            f.require(int(fold["n_held"]) == len(held) and int(fold["n_input"]) == len(held)
                      and int(fold["n_donor_products"]) == 17 and fold["n_fit"] == fold["n_pool"],
                      "incomplete fold")
            test = x[held]
            cuts = np.array([float(fold["t"+str(t)]) for t in f.TARGETS])
            f.require(np.all(expected[held, 2:] == cuts), "inconsistent fold threshold")
            if frozen:
                check = test[..., 0]
                if method == "z":
                    mean = np.array([float(fold[c+"_mean"]) for c in ("m", "d")])
                    sd = np.array([float(fold[c+"_sd"]) for c in ("m", "d")])
                    f.require((sd > 0).all(), "invalid frozen scale")
                    check = ((test-mean)/sd).sum(-1)
                # inc_fuse records column-wise moments but scores with a two-column
                # reduction. Roundoff can break exact ties. Keep the accepted P scores.
                scores = expected[held, :2]
                f.require(np.allclose(check, scores, atol=1e-12, rtol=1e-12), "frozen score mismatch")
                flags = scores[:, None, :] > cuts[None, :, None]
                alarms[0, held] = flags.reshape(len(held), -1)
                continue

            digest = f.sha("\n".join(rows[i]["pair_id"] for i in pool).encode())
            f.require(len(pool) == int(fold["n_fit"]) and digest == fold["fit_sha"], "fold donors")
            for idx, donors in repeated_donors(weights, product, k, pool):
                train = x[donors, 1]
                if method == "z":
                    mean, sd = train.mean(1), train.std(1)
                    # Constant donor columns have no defined z score.
                    zero = (sd == 0) | (np.ptp(train, axis=1) == 0)
                    valid[idx[zero.any(1)]] = False
                    sd[zero] = 1.
                    calibration = ((train-mean[:, None])/sd[:, None]).sum(-1)
                    scores = ((test-mean[:, None, None])/sd[:, None, None]).sum(-1)
                else:
                    scores, calibration = test[None, ..., 0], train[..., 0]
                size = calibration.shape[1]
                kth = [size-1-size*t//100 for t in f.TARGETS]
                gates = np.partition(calibration, kth, axis=1)[:, kth]
                flags = scores[:, :, None, :] > gates[:, None, :, None]
                alarms[np.ix_(idx, held)] = flags.reshape(len(idx), len(held), -1)
                if idx[0] == 0:
                    actual = np.column_stack((scores[0], np.broadcast_to(gates[0], (len(held), 2))))
                    f.require(valid[0] and np.allclose(actual, expected[held], atol=1e-12, rtol=1e-12),
                              "point score or threshold mismatch")
    saved = np.array([[int(r[k]) for k in METRICS] for r in rows])
    f.require(np.array_equal(alarms[0], saved), "per-pair decision mismatch")
    return alarms, valid


def summarize(refs, samples, den):
    table = []
    for (arm, policy, method, support), (counts, point) in samples.items():
        comparisons = [("", "")]
        if method == "z":
            comparisons.append((arm, "m"))
        comparisons.extend((ref, method) for ref in refs if ref != arm)
        for ref, other in comparisons:
            base = samples.get((ref, policy, other, support))
            if ref and base is None:
                continue
            delta = (counts - base[0] if ref else counts)/den[:, None]
            for j, metric in enumerate(METRICS):
                ds = delta[1:, j]
                ds = ds[np.isfinite(ds)]
                f.require(len(ds), "no valid paired draws")
                lo, hi = np.quantile(ds, [.025, .975])
                rec = dict(policy=policy, support=support, arm=arm, method=method, reference=ref,
                           ref_method=other, metric=metric, n=den[0], count=int(counts[0, j]),
                           value=counts[0, j]/den[0], contrast=delta[0, j], lo=lo, hi=hi, draws=len(ds))
                if ref:
                    rec.update(ref_count=int(base[0][0, j]), add=int((point[:, j] > base[1][:, j]).sum()),
                               drop=int((point[:, j] < base[1][:, j]).sum()))
                table.append(rec)
    return table


def estimate(pairs, cases, folds, arms, refs, draws, seed):
    ids = sorted(pairs)
    products, product = np.unique([pairs[i][1] for i in ids], return_inverse=True)
    f.require(len(products) == 18, "expected 18 products")
    weights = bootstrap(len(products), draws, seed)
    mult = weights[:, product]
    den = mult.sum(1)
    samples, skipped = {}, []
    for arm in arms:
        for policy in ("batch", "parent"):
            for method in ("m", "z"):
                by = {}
                for sup in SUPPORTS:
                    key = arm, policy, method, sup
                    rows, fit = cases[key], folds[key]
                    missing = Counter(r["status"] for r in rows.values() if r["status"] != "ok")
                    partial = Counter(r["status"] for r in fit.values() if r["status"] != "ok")
                    if len(rows) != len(ids) or missing or partial:
                        skipped.append(dict(key=key, absent=len(ids)-len(rows), cases=missing, folds=partial))
                        continue
                    by[sup] = decisions([rows[i] for i in ids], fit, product, weights, method, policy)
                if len(by) == 2:
                    (a, va), (b, vb) = by.values()
                    joint = a & b
                    joint[:, :, 1::2] = a[:, :, 1::2] | b[:, :, 1::2]
                    by["joint"] = joint, va & vb
                for sup, (flags, valid) in by.items():
                    counts = np.einsum("di,dij->dj", mult, flags, dtype=np.int64).astype(float)
                    counts[~valid] = np.nan
                    samples[arm, policy, method, sup] = counts, flags[0].copy()
    table = summarize(refs, samples, den)
    return table, dict(products=products.tolist(), weights_sha=f.sha(weights.tobytes()), skipped=skipped)


def run(args):
    f.require(set(args.refs) <= set(args.arms) and len(set(args.arms)) == len(args.arms)
              and len(set(args.refs)) == len(args.refs), "duplicate arms or invalid references")
    f.require(not args.out.exists(), "out must be a new directory")
    hashes = {}
    pairs, cases, folds = load(args.fuse, args.arms, hashes)
    table, audit = estimate(pairs, cases, folds, args.arms, args.refs, args.draws, args.seed)
    audit.update(command=shlex.join([sys.executable, "-B", "-m", "e002.inc_fuse_stats", *sys.argv[1:]]),
                 cwd=str(Path.cwd()), module=f.sha(Path(__file__).read_bytes()),
                 inc_fuse=f.sha(Path(f.__file__).read_bytes()), numpy=np.__version__, inputs=hashes,
                 arms=args.arms, refs=args.refs, draws=args.draws, seed=args.seed, feature=f.FEATURE,
                 pairs=len(pairs), batches=Counter(v[0] for v in pairs.values()),
                 resampling="Product multiplicities shared across batches, arms, supports, methods and policies."
                 " Exclude all copies of held product. Refit batch normal mean, population SD and strict >"
                 " cutoff at descending index floor(n*target/100). P R1 transform and cutoff frozen.",
                 scope="Only complete series and complete fits. Joint = both detect, either false alarm."
                 " Original decisions verified per pair. Value is fraction, contrast = value minus reference"
                 " or value alone. Add/drop count events on original pairs. Descriptive 95% percentile intervals"
                 " use paired draws with defined scores (exclude zero donor SD for z).")
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out/"stats.csv"
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "policy", "support", "arm", "method", "reference", "ref_method", "metric", "n", "count",
            "value", "contrast", "lo", "hi", "draws", "ref_count", "add", "drop"))
        writer.writeheader()
        writer.writerows(table)
    audit["sha"] = {path.name: f.sha(path.read_bytes())}
    (args.out/"audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n")
    print(args.out, len(table), "estimates,", len(audit["skipped"]), "incomplete series")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fuse", type=Path, required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--refs", nargs="+", required=True)
    p.add_argument("--draws", type=int, default=4000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
