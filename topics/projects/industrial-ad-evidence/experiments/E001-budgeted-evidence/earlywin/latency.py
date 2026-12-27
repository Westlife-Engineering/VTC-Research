"""K10. Paired wall times conditional on product mix, same board within comparison."""

import csv
import numpy as np
from common import parent_file, read_jsonl, save
from earlywin.core import population, PRODUCTS6
from scorecard import parents, read, table


def audit(run, manifest):
    ids = [r["id"] for r in manifest]
    assert len(ids) == len(set(ids)) == 506
    cfg = read(run, "protocol.json")
    assert tuple(cfg["products"]) == PRODUCTS6
    observations = read(run, "occupancy.json")["samples"]
    assert observations and not any(x.get("foreign") or x.get("error") for x in observations)
    board = {x["state"].split(",")[0] for x in observations}
    assert len(board) == 1
    samples = read_jsonl(parent_file(run, "latency.jsonl"))
    assert max(x["err"] for x in samples) == 0
    assert len(samples) == len(cfg["arms"]) * (60 + 2 * 506)
    out = {}
    peaks = {}
    for arm in cfg["arms"]:
        times = []
        scores = []
        subset = [x for x in samples if x["arm"] == arm]
        peaks[arm] = max(x["peak_mib"] for x in subset)
        for stage in ("forward", "reverse"):
            obs = {x["id"]: x for x in subset if x["stage"] == stage}
            assert len(obs) == len(ids) and all(obs[r["id"]]["product"] == r["product"] for r in manifest)
            times.append([obs[i]["ms"] for i in ids])
            scores.append([obs[i]["score"] for i in ids])
        assert scores[0] == scores[1]
        out[arm] = np.array(times).T
    return out, peaks, next(iter(board))


def sample(summary, detail, run, assignment, manifest, gate):
    data, peaks, board = audit(run, manifest)
    groups = np.array([r["product"] for r in manifest])
    masks = {p: (groups == p) for p in PRODUCTS6}
    rng = np.random.default_rng(841241)
    draws = np.concatenate(
        [rng.choice(np.flatnonzero(m), size=(4000, m.sum())) for m in masks.values()], axis=1
    )
    full = data["full.23"]
    if "exact.23" in data:
        data["gate.23"] = np.where(np.array([gate[p] for p in groups])[:, None], data["exact.23"], full)
        peaks["gate.23"] = max(peaks.values())
    for arm, x in data.items():
        cheap = data.get("full.16", full)
        d = (x - full).mean(1)
        c = (x - cheap).mean(1)
        low, high = np.quantile(d[draws].mean(1), [0.025, 0.975])
        low16, high16 = np.quantile(c[draws].mean(1), [0.025, 0.975])
        summary.append(
            dict(
                series=assignment,
                board=board,
                arm=arm,
                n=506,
                mean=x.mean(),
                p50_single=np.median(x),
                p95_single=np.quantile(x, 0.95),
                forward=x[:, 0].mean(),
                reverse=x[:, 1].mean(),
                p95_workpiece=np.quantile(x.mean(1), 0.95),
                delta=d.mean(),
                lo=low,
                hi=high,
                win=int((d < 0).sum()),
                peak_mib=peaks[arm],
                delta16=c.mean() if "full.16" in data else None,
                lo16=low16 if "full.16" in data else None,
                hi16=high16 if "full.16" in data else None,
            )
        )
        for p, m in masks.items():
            detail.append(
                dict(
                    series=assignment,
                    arm=arm,
                    product=p,
                    n=int(m.sum()),
                    mean=x[m].mean(),
                    p95_single=np.quantile(x[m], 0.95),
                    forward=x[m, 0].mean(),
                    reverse=x[m, 1].mean(),
                    delta=d[m].mean(),
                    f_delta=(x[m, 0] - full[m, 0]).mean(),
                    r_delta=(x[m, 1] - full[m, 1]).mean(),
                    wins=int((d[m] < 0).sum()),
                )
            )


def main():
    k4, k7, k6 = parents()[:3]
    gates = {}
    rows = []
    cache = []
    info = {r["id"]: r for r in csv.DictReader(parent_file(k6, "samples.csv").open())}
    for p in PRODUCTS6:
        _, allrows = population(p)
        rows.extend(allrows[16:])
        rec = dict(product=p)
        for key, subset in (("fit", allrows[:16]), ("dev", allrows[16:])):
            for name in (
                "matched",
                "multi",
                "pairs",
                "extra_patch_pairs",
                "extra_patch",
                "extra_b7",
                "false_near",
                "wrong_nearest",
            ):
                rec[key + "_" + name] = sum(int(info[r["id"]][name]) for r in subset)
            rec[key + "_saved"] = float(np.mean([784 - int(info[r["id"]]["n"]) for r in subset]))
            rec[key + "_changed"] = sum(int(info[r["id"]]["n"]) != 784 for r in subset)
        gates[p] = rec["fit_saved"] >= 128
        rec["gate"] = gates[p]
        cache.append(rec)
    summary = []
    detail = []
    sample(summary, detail, k4, "K04", rows, gates)
    sample(summary, detail, k7, "K07", rows, gates)
    table("summary.csv", summary)
    table("by-product.csv", detail)
    table("cache.csv", cache)
    save(
        "summary.json",
        dict(
            summary=summary,
            gate=gates,
            cache=cache,
            comparison="B23 full same run, forward/reverse averaged by ID, product stratified 4000 paired resamples",
        ),
    )


if __name__ == "__main__":
    main()
