"""Cross the same shape and branch at every threshold. Physical distances use source pixels."""

import csv
import numpy as np
from common import OUT, parent_file, save, expired
from scorecard import parents, read, table
from contrast.score import P
from dose.prefix_law import (
    VIEWS,
    ARMS,
    TASKS,
    BUDGET,
    generate,
    evaluate,
    partition,
    mask_pixels,
    groups,
    gate,
    cutoff_law,
)

R = (2048 / (2 * np.pi)) ** 0.5
RULES = ("circle", "axis", "high", "low", "guarded_prefix", "physical", "inverse", "highnormal")


def positions(pair, n):
    return (np.stack(np.divmod(pair, n), axis=-1) + 0.5) * 1024 / n


def product(p, plan, prior):
    cfg = read(plan)
    rows = groups(p)[0][16:]
    pos = np.array([r["label"] for r in rows], bool)
    tiny = np.array([r["label"] and r["tiny"] for r in rows], bool)
    with np.load(parent_file(plan, p + ".npz")) as f:
        assert f["ids"].tolist() == [r["id"] for r in rows]
        far, gap = f["far"], f["gap"]
    with np.load(parent_file(cfg["fixed"], p + ".npz")) as f:
        score = {k: f[k + ".score"][: len(rows) + 16] for k in ("mean", "280b12", "588b12f", "784b12f")}
    with np.load(parent_file(cfg["coords"], p + ".npz")) as f:
        loc = {k: f[k] for k in VIEWS}
    values = {k: np.zeros((len(rows), 4, 3, len(TASKS))) for k in VIEWS}
    sep = {}
    for k in VIEWS:
        n = int(k[:3]) // 14 * 15 if k[0].isdigit() else 840
        y = positions(loc[k], n)
        sep[k] = np.linalg.norm(y[:, 0] - y[:, 1], axis=1)
    for i in np.flatnonzero(pos):
        expired()
        r = rows[i]
        y, x = mask_pixels(r["mask_path"], r["mask_sha256"])
        mask = np.sort(y.astype(np.int64) * 1024 + x)
        regions = partition(mask)
        for k in VIEWS:
            n = int(k[:3]) // 14 * 15 if k[0].isdigit() else 840
            for j, order in enumerate(generate(loc[k][i], n)):
                values[k][i, j] = evaluate(order, mask, regions, r["tiny"])[0]
    np.savez_compressed(
        OUT / (p + ".npz"),
        **values,
        **{k + ".sep": v for k, v in sep.items()},
        tiny=tiny,
        pos=pos,
        ids=[r["id"] for r in rows],
        gap=gap,
        far=far
    )
    metric = []
    events = []
    for arm in ARMS:
        fixed = arm in ("588f", "784f")
        name = arm[:3] + "b12f" if fixed else "mean"
        s = score[name]
        thresholds, mass = cutoff_law(s[16:][~pos])
        cuts = np.r_[max(s[:16]), thresholds][:, None]
        alert = s[None, 16:] > cuts
        if fixed:
            high = np.ones_like(alert)
            base = upper = name + ".old"
        else:
            x = score["280b12"][None, 16:]
            high = gate(x, cuts, "r15")
            pool = (x - 1.5 > cuts) & far
            if arm == "guardWide":
                high |= pool & (gap <= 1)
            if arm in ("wide", "farWide"):
                high |= pool
            base = "280b12.old" if arm in ("VH", "wide") else "280b12.mix"
            upper = "shape50.old"
        distances = np.where(high, sep[upper], sep[base])
        out = (
            np.where(high[:, :, None, None, None], values[upper], values[base])
            * alert[:, :, None, None, None]
        )
        for i in np.flatnonzero(alert[0] & pos):
            d = distances[0, i]
            record = dict(
                product=p,
                arm=arm,
                id=rows[i]["id"],
                high=high[0, i],
                tiny=tiny[i],
                distance=d,
                band=np.searchsorted([R, 2 * R, 4 * R], d),
            )
            for k in ("tiny_half", "tiny_cover", "ends_hit", "ends_half", "main_hit"):
                for j, tag in enumerate(("circle", "axis")):
                    record[tag + "_" + k] = out[0, i, j, 1, TASKS.index(k)]
            events.append(record)
        choices = dict(
            circle=0,
            axis=1,
            high=high.astype(int),
            low=(~high).astype(int),
            guarded_prefix=high.astype(int) * 3,
            physical=(distances <= 2 * R).astype(int),
            inverse=(distances > 2 * R).astype(int),
            highnormal=2 * high.astype(int),
        )
        for key, j in choices.items():
            v = (
                out[:, :, j]
                if isinstance(j, int)
                else out[np.arange(len(cuts))[:, None], np.arange(len(rows)), j]
            )
            for b, area in enumerate(BUDGET):
                row = dict(product=p, arm=arm, rule=key, area=area)
                for t, task in enumerate(TASKS):
                    totals = v[:, :, b, t].sum(1)
                    row[task] = totals[0]
                    row[task + "_14"] = mass @ totals[1:]
                    if task.startswith("tiny_"):
                        row["m14" + task[4:]] = row[task + "_14"] / tiny.sum()
                    if task in ("tiny_half", "tiny_hit", "ends_hit", "ends_half"):
                        diff = v[0, :, b, t] - out[0, :, 0, b, t]
                        row[task + "_up"] = (diff > 0).sum()
                        row[task + "_down"] = (diff < 0).sum()
                if key in ("circle", "axis"):
                    check = prior[p, arm, key, area]
                    for t in (*TASKS, "m14_half", "m14_cover"):
                        assert abs(row[t] - float(check[t])) < 1.0e-11
                metric.append(row)
    print(p, len(metric), flush=True)
    return metric, events


def main():
    plan, law = parents()[:2]
    prior = {
        (r["product"], r["arm"], r["rule"], int(r["area"])): r
        for r in csv.DictReader(parent_file(law, "by.csv").open())
    }
    by = []
    events = []
    for p in P:
        rows, ev = product(p, plan, prior)
        by.extend(rows)
        events.extend(ev)
    table("by.csv", by)
    table("events.csv", events)
    agg = []
    bands = []
    for arm in ARMS:
        for key in RULES:
            for area in BUDGET:
                batch = [r for r in by if r["arm"] == arm and r["rule"] == key and r["area"] == area]
                row = dict(arm=arm, rule=key, area=area)
                for t in batch[0]:
                    if t in ("arm", "rule", "area", "product"):
                        continue
                    v = np.array([r[t] for r in batch])
                    row[t] = v.mean() if t.startswith("m14") else v.sum()
                    if t in ("m14_half", "m14_cover"):
                        base = np.array([float(prior[r["product"], arm, "circle", area][t]) for r in batch])
                        d = v - base
                        row[t + "_lo5"] = (d.sum() - d.max()) / 5
                        row[t + "_hi5"] = (d.sum() - d.min()) / 5
                agg.append(row)
        for high in (True, False):
            for bin_ in (-1, 0, 1, 2, 3):
                batch = [
                    r
                    for r in events
                    if r["arm"] == arm and r["high"] == high and (bin_ < 0 or r["band"] == bin_)
                ]
                if not batch:
                    continue
                n = sum(r["tiny"] for r in batch)
                a = dict(arm=arm, high=high, band=bin_, n=len(batch), tiny=n)
                for key in ("tiny_half", "tiny_cover", "ends_hit", "ends_half", "main_hit"):
                    for tag in ("circle", "axis"):
                        k = tag + "_" + key
                        a[k] = sum(r[k] for r in batch) / (max(n, 1) if key == "tiny_cover" else 1)
                bands.append(a)
    table("summary.csv", agg)
    table("distance.csv", bands)
    save(
        "summary.json",
        dict(
            plan=plan,
            law=law,
            verified=True,
            R=R,
            rules=RULES,
            definitions="High = 784 requested or fixed 588f/784f. Band in <=R, <=2R, <=4R, >4R, -1 pooled among alarms.",
        ),
    )


if __name__ == "__main__":
    main()
