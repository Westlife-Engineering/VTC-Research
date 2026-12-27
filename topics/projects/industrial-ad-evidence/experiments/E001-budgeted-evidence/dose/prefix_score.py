"""Evaluate nested budgets only after all pixel orders have been frozen."""

import csv
import numpy as np
from common import OUT, parent_file, save, expired
from scorecard import read, parents, table
from evidence.verify import groups, mask_pixels
from contrast.score import P
from dose.prefix import K, BUDGET
from dose.regions import partition

TASKS = (
    "hit",
    "half",
    "tiny_hit",
    "tiny_half",
    "tiny_cover",
    "ends_hit",
    "ends_half",
    "ends_min",
    "ends_total",
    "main_hit",
    "main_half",
)
DOSES = np.array(BUDGET)
INF = K + 1


def counts(ids, mask):
    rank = np.flatnonzero(np.isin(ids, mask, assume_unique=True)) + 1
    hit = rank[0] if len(rank) else INF
    top = (len(mask) - 1) // 2
    half = rank[top] if top < len(rank) else INF
    area = np.searchsorted(rank, DOSES, side="right")
    return hit, half, area / len(mask)


def evaluate(ids, mask, regions, tiny):
    hit, half, cover = counts(ids, mask)
    good = DOSES >= half
    row = [DOSES >= hit, good, (DOSES >= hit) & tiny, good & tiny, cover * tiny]
    order = [hit, half]
    for key in ("ends", "main"):
        sub = regions[key]
        if len(sub) > 1:
            x, y = [counts(ids, v) for v in sub[:2]]
            both = max(x[0], y[0])
            each = max(x[1], y[1])
            z = np.minimum(x[2], y[2])
        else:
            both, each, z = INF, INF, DOSES * 0.0
        order.extend([both, each])
        row.extend([DOSES >= both, DOSES >= each])
        if key == "ends":
            row.extend([z, good & (len(sub) > 1)])
    return np.stack(row, axis=1), order


def score(job, baseline):
    cfg = read(job)
    arm = cfg["arm"]
    keys = cfg["keys"]
    panel = []
    trial = []
    outcomes = []
    for p in P:
        rows = groups(p)[0][16:]
        with np.load(parent_file(cfg["plan"], p + ".npz")) as f:
            meta = {k: f[k] for k in ("ids", "early", "far", "guard")}
        with np.load(parent_file(job, p + ".npz")) as f:
            idx = list(f["index"])
            values = f["order"]
        assert meta["ids"].tolist() == [r["id"] for r in rows]
        for i, r in enumerate(rows):
            if not r["label"]:
                continue
            expired()
            y, x = mask_pixels(r["mask_path"], r["mask_sha256"])
            mask = np.sort(y.astype(np.int64) * 1024 + x)
            reg = partition(mask)
            out = np.zeros((len(keys), len(BUDGET), len(TASKS)))
            prefix = np.full((len(keys), 6), INF)
            alert = i in idx
            if alert:
                for j, seq in enumerate(values[idx.index(i)]):
                    out[j], prefix[j] = evaluate(seq, mask, reg, bool(r["tiny"]))
            base = baseline[arm, r["id"]]
            assert alert == (base["alert"] == "True")
            assert abs(out[0, 1, 4] - float(base["cover"]) * r["tiny"]) < 1.0e-14 and out[0, 1, 1] == int(
                base["half"]
            )
            if "delay2048" in keys:
                np.testing.assert_array_equal(out[0, :2], out[keys.index("delay2048"), :2])
            trial.append(
                dict(
                    arm=arm,
                    id=r["id"],
                    product=p,
                    early=meta["early"][i],
                    far=meta["far"][i],
                    guard=meta["guard"][i],
                    tiny=bool(r["tiny"]),
                    main=len(reg["main"]) > 1,
                    ends=len(reg["ends"]) == 2,
                    label_area=len(mask),
                    alert=alert,
                )
            )
            outcomes.append(out)
            panel.append(prefix)
        print(arm, p, len(trial), flush=True)
    assert len(trial) == 275
    np.savez_compressed(
        OUT / (arm + ".npz"),
        ids=[r["id"] for r in trial],
        values=outcomes,
        ranks=panel,
        keys=keys,
        metrics=TASKS,
    )
    return trial, np.stack(outcomes)


def summarize(trial, x, arm, keys):
    def col(k):
        return np.array([r[k] for r in trial])

    prod = col("product")
    segments = dict(
        all=np.ones(275, bool),
        tiny=col("tiny"),
        other=~col("tiny"),
        early_far=col("early") & col("far"),
        early_near=col("early") & ~col("far"),
        not_early=~col("early"),
        guard=col("guard"),
        other_far=col("early") & col("far") & ~col("guard"),
        **{p: prod == p for p in P}
    )
    rng = np.random.default_rng(29115)
    counts = np.zeros((4096, len(prod)), dtype=np.int16)
    for p in P:
        ix = np.flatnonzero(prod == p)
        counts[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=len(counts))
    results = []
    inference = []
    for label, q in segments.items():
        totals = x[q].sum(0)
        for j, key in enumerate(keys):
            for b, area in enumerate(BUDGET):
                n = totals[j, b]
                head = dict(arm=arm, segment=label, rule=key, area=area)
                record = dict(
                    **head,
                    n=q.sum(),
                    alert=(q & col("alert")).sum(),
                    tiny=(q & col("tiny")).sum(),
                    main=(q & col("main")).sum(),
                    ends=(q & col("ends")).sum()
                )
                for m, task in enumerate(TASKS):
                    denom = 1
                    if task in ("tiny_cover", "ends_min"):
                        denom = max(record["tiny" if task == "tiny_cover" else "ends"], 1)
                    record[task] = n[m] / denom
                    d = x[:, j, b, m] - x[:, 0, b, m]
                    record[task + "_gain"] = ((d > 0) & q).sum()
                    record[task + "_loss"] = ((d < 0) & q).sum()
                    if (
                        label == "all"
                        and j
                        and task in ("tiny_hit", "tiny_half", "ends_hit", "ends_half", "main_hit")
                    ):
                        y = counts @ d
                        lo, hi = np.quantile(y, [0.025, 0.975])
                        diff = np.array([d[prod == p].sum() for p in P])
                        inference.append(
                            dict(
                                **head,
                                metric=task,
                                delta=d.sum(),
                                lo=lo,
                                hi=hi,
                                products_up=(diff > 0).sum(),
                                products_down=(diff < 0).sum(),
                                min5=diff.sum() - diff.max(),
                                max5=diff.sum() - diff.min()
                            )
                        )
                results.append(record)
    return results, inference


def main():
    jobs = parents()[:4]
    check = parents()[4]
    ref = {(r["arm"], r["id"]): r for r in csv.DictReader(parent_file(check, "full.csv").open())}
    rows = []
    stats = []
    all_ = []
    for job in jobs:
        cfg = read(job)
        trial, x = score(job, ref)
        rows.extend(trial)
        v, z = summarize(trial, x, cfg["arm"], cfg["keys"])
        all_.extend(v)
        stats.extend(z)
    table("events.csv", rows)
    table("summary.csv", all_)
    table("paired.csv", stats)
    save(
        "summary.json",
        dict(
            jobs=jobs,
            base=check,
            metrics=TASKS,
            budgets=BUDGET,
            boot=4096,
            seed=29115,
            ranks=["hit", "half", "ends_hit", "ends_half", "main_hit", "main_half"],
            censored=INF,
            verified="Each old view at 2048 equals previous support. Each prefix is nested.",
        ),
    )


if __name__ == "__main__":
    main()
