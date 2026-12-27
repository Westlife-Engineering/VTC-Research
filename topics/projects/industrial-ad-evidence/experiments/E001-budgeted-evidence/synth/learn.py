"""Grouped cross-fitting of action-value targets. Uses only prior fit interventions."""

from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np

from synth.edits import digest, TEMPLATES
from synth.measure import select, summarize, utility, VARIANTS

ALPHA = 10.0
FOLDS = 4


def verified_records(root, ids):
    records = []
    manifest = root / "roles/manifest.jsonl"
    revisions = set()
    for run in ids:
        base = root / "runs" / run
        artifacts = json.loads((base / "artifacts.json").read_bytes())
        for name in ["selection.json", "triplets.jsonl", "source.json"]:
            assert digest((base / name).read_bytes()) == artifacts[name]["sha256"]
        src = json.loads((base / "source.json").read_text())
        revisions.add(tuple(src[k] for k in ("engine.py", "synth/measure.py", "synth/edits.py")))
        plan = json.loads((base / "selection.json").read_bytes())
        assert plan["manifest_hash"] == digest(manifest.read_bytes())
        args = plan["args"]
        rows = select(manifest, args["products"], args["start"], args["stop"], args["shards"], args["shard"])
        assert plan["inputs"] == [r["id"] for r in rows]
        chunk = [json.loads(l) for l in (base / "triplets.jsonl").read_text().splitlines()]
        assert [(r["id"], r["product"], r["edit"]["template"]) for r in chunk] == [
            (r["id"], r["product"], t) for r in rows for t in args["templates"]
        ]
        records.extend(chunk)
    assert len(revisions) == 1
    by_id = defaultdict(dict)
    for r in records:
        t = r["edit"]["template"]
        assert t not in by_id[r["id"]]
        by_id[r["id"]][t] = r
    assert len({tuple(sorted(row)) for row in by_id.values()}) == 1
    return sorted(records, key=lambda r: (r["id"], r["edit"]["template"]))


def fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    mu, scale = x.mean(0), np.maximum(1e-7, x.std(0))
    z = (x - mu) / scale
    w = np.linalg.solve(z.T @ z + ALPHA * np.eye(z.shape[1]), z.T @ (y - y.mean(0))) / scale[:, None]
    return dict(weights=w.tolist(), bias=(y.mean(0) - mu @ w).tolist())


def predict(model, x):
    return np.asarray(x) @ np.asarray(model["weights"]) + np.asarray(model["bias"])


def metrics(scores):
    base, defect, nuisance = scores.T
    j = defect - np.maximum(base, nuisance)
    return dict(
        j=float(j.mean()),
        win=int(sum(j > 0)),
        tp=int(sum(defect > 0)),
        fp=int(sum(nuisance > 0)),
        fp_base=int(sum(base > 0)),
    )


def rgb(v):
    f = v["features"]
    return f["global_stats"] + f["nw"] + f["se"] + [f["recon_swap"], f["recon_full"]]


def risk(v, arm):
    s = v["answers"][arm]["score"]
    return [s**i for i in range(1, 6)]


def labels(r, other):
    a, b = [utility(r, k) for k in ("k144", other)]
    se = TEMPLATES[r["edit"]["template"]][3] == 1
    pos = int(se) if other == "full" else (1 if se else -1)
    return [
        b["j"] - a["j"],
        b["d"] - a["d"],
        abs(b["d"]) - abs(a["d"]),
        r["variants"]["defect"]["features"]["recon_" + other],
        pos,
    ]


def scores(records, arm):
    return np.array([[r["variants"][v]["answers"][arm]["score"] for v in VARIANTS] for r in records])


def report(low, high, action, count):
    """Exact expectation over joint reassignment of action schedules to pieces."""
    chosen = np.where(action, high, low)
    n = len(chosen)
    win = lambda s: s[:, 1] > np.maximum(s[:, 0], s[:, 2])
    rolled = [metrics(np.where(np.roll(action, by, axis=0), high, low)) for by in range(0, n, count)]
    return dict(
        **metrics(chosen),
        n=n,
        n_actions=action.sum(0).tolist(),
        rescue=int(sum(win(chosen) & ~win(low))),
        loss=int(sum(~win(chosen) & win(low))),
        shuffled_win=float(np.mean([v["win"] for v in rolled])),
        shuffled_j=float(np.mean([v["j"] for v in rolled])),
    )


def crossfit(records, train_t, test_t, other, path):
    """One product per call. Inputs all within one native resolution stratum."""
    assert len({tuple(r["size"]) for r in records}) == len({r["product"] for r in records}) == 1
    test = [r for r in records if r["edit"]["template"] in test_t]
    train = [r for r in records if r["edit"]["template"] in train_t]
    ids = sorted({r["id"] for r in test})
    assert len(ids) >= 2 * FOLDS
    fold = {item: i % FOLDS for i, item in enumerate(ids)}
    n, count = len(test), len(test_t)
    assert len(train) == len(ids) * len(train_t) and len(test) == len(ids) * count
    low, high = scores(test, "k144"), scores(test, other)
    flags, models = {}, []
    teacher = np.array([labels(r, other) for r in test])
    unedited = lambda r: r["variants"]["base"]
    current = lambda r: r["variants"]["defect"]
    a1 = {
        "rgb": lambda r: unedited(r)["features"]["global_stats"],
        "risk": lambda r: risk(unedited(r), "k72"),
    }
    names = ("paired", "delta", "absolute", "recon", "position")
    preds = {name: np.zeros_like(low) for name in (*names, "risk")}
    cheap = {name: np.zeros(n) for name in a1}
    for i in range(FOLDS):
        tr = [r for r in train if fold[r["id"]] != i]
        take = [j for j, r in enumerate(test) if fold[r["id"]] == i]
        targets = np.asarray([labels(r, other) for r in tr])
        for name, extract in a1.items():
            xs = np.asarray([extract(r) for r in tr]).reshape(-1, len(train_t), 5)
            ys = targets[:, :1].reshape(-1, len(train_t), 1)
            m = fit(xs.mean(1), ys.mean(1))
            models.append(dict(fold=i, family="clean_" + name, **m))
            cheap[name][take] = predict(m, [extract(test[j]) for j in take]).ravel()
        for family, extract in [("current", rgb), ("risk", lambda v: risk(v, "k144"))]:
            m = fit([extract(current(r)) for r in tr], targets)
            models.append(dict(fold=i, family=family, **m))
            yhat = predict(m, [extract(current(r)) for r in tr])
            threshold = np.median(yhat, axis=0) if other == "full" else np.zeros(len(names))
            models[-1]["threshold"] = threshold.tolist()
            for k, v in enumerate(VARIANTS):
                pred = predict(m, [extract(test[j]["variants"][v]) for j in take]) - threshold
                if family == "current":
                    for idx, name in enumerate(names):
                        preds[name][take, k] = pred[:, idx]
                else:
                    preds["risk"][take, k] = pred[:, 0]
    flags["never"] = np.zeros_like(low, dtype=bool)
    flags["always"] = ~flags["never"]
    flags["oracle"] = np.repeat((teacher[:, :1] > 0), 3, axis=1)
    flags["coverage"] = np.repeat((teacher[:, 4:5] > 0), 3, axis=1)
    for name, pred in preds.items():
        flags[name] = pred > 0
    for name, values in {**cheap, "oracle": teacher[:, 0]}.items():
        order = np.argsort(-values.reshape(-1, count).mean(1), kind="stable")
        chosen = np.zeros(len(ids), dtype=bool)
        chosen[order[: len(ids) // 2]] = True
        flags["clean_" + name] = np.repeat(chosen, count * 3).reshape(-1, 3)
    raw = dict(
        models=models,
        fold=fold,
        inputs=[(r["id"], r["edit"]["template"]) for r in test],
        clean=cheap,
        current=preds,
        flags=flags,
        y=teacher,
        low=low,
        high=high,
    )
    path.write_text(json.dumps(raw, allow_nan=False, default=lambda a: a.tolist()))
    return {name: report(low, high, mask, count) for name, mask in flags.items()}


def contrast(rs):
    keys = rs[0]["variants"]["base"]["answers"]
    js = np.array([[utility(r, k)["j"] for k in keys] for r in rs])
    win = js > 0
    a = list(keys).index("k144")
    times = {k: float(np.median([r["variants"]["defect"]["answers"][k]["read_s"] for r in rs])) for k in keys}
    rng = np.random.default_rng(32749)
    items = sorted(set(r["id"] for r in rs))
    assert [r["id"] for r in rs] == [i for i in items for _ in range(len(rs) // len(items))]
    draw = rng.integers(len(items), size=(5000, len(items)))

    def ci(x):
        diff = x.astype(float) - x[:, a : a + 1]
        by_item = diff.reshape(len(items), -1, len(keys)).mean(1)
        delta = by_item[draw].mean(1)
        return dict(zip(keys, np.quantile(delta, [0.025, 0.975], axis=0).T.tolist()))

    return dict(**summarize(rs), win_ci=ci(win), j_ci=ci(js), read_seconds=times)


def main():
    out = Path(os.environ["IED_OUT"])
    ids = json.loads((out / "config.json").read_text())["parent_run_ids"]
    rows = verified_records(Path(os.environ["IED_ROOT"]), ids)
    stats = dict()
    for p in sorted(set(r["product"] for r in rows)):
        records = [r for r in rows if r["product"] == p]
        assert len({r["id"] for r in records}) == 16
        assert all(r["edit"]["template"] in range(4) for r in records) and len(records) == 64
        result = stats[p] = {}
        for split, ts in dict(scratch=(0, 1), spot=(2, 3)).items():
            subset = [r for r in records if r["edit"]["template"] in ts]
            summary = result[split] = contrast(subset)
            for side, t in zip(["se", "nw"], ts):
                summary[side] = summarize([r for r in subset if r["edit"]["template"] == t])
            for action in ("swap", "full"):
                summary[action] = crossfit(records, (0, 1), ts, action, out / f"{p}-{split}-{action}.json")
            print(p, split, "n", len(subset))
            for arm, x in summary["arms"].items():
                print(arm, *[round(x[k], 4) for k in ("d", "n", "j", "win", "win_up", "win_down")])
    (out / "summary.json").write_text(json.dumps(stats, allow_nan=False))


if __name__ == "__main__":
    main()
