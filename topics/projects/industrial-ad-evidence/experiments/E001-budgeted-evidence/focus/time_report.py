"""R05 audit. Paired differences in mean and p95 by bootstrapping workpieces."""

import json
import numpy as np
from collections import defaultdict

from common import PRODUCTS, EXPAND, OUT, read_jsonl, parent_file, save, sha
from evidence.verify import groups
from scorecard import table
from timing import stat


def main():
    score, clock = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    plan = json.loads(parent_file(clock, "protocol.json").read_text())
    runs = json.loads(parent_file(clock, "summary.json").read_text())
    readers = json.loads(parent_file(score, "summary.json").read_text())
    checks = json.loads(parent_file(clock, "occupancy.json").read_text())["samples"]
    assert checks and not any(v.get("error") or v.get("foreign") for v in checks)
    assert plan["products"] == list(PRODUCTS + EXPAND) and plan["mode"] == "measure"
    obs = read_jsonl(parent_file(clock, "latency.jsonl"))
    records = defaultdict(dict)
    for v in obs:
        key = v["product"], v["arm"], v["stage"]
        assert v["id"] not in records[key] and v["k"] == 0
        records[key][v["id"]] = v
    rng = np.random.default_rng(32749)
    arms = plan["arms"]
    n = 0
    product_rows, bs = [], []
    data = defaultdict(list)
    for p in PRODUCTS + EXPAND:
        rows, h, g, refs = groups(p)
        src = json.loads(parent_file(score, p + "-predictions.json").read_text())
        assert src["ids"] == [r["id"] for r in rows + h]
        order = sorted(range(16, len(rows)), key=lambda i: sha(("R05/32749/" + rows[i]["id"]).encode()))
        ids = [rows[i]["id"] for i in order]
        bs.append(rng.integers(n, n + len(ids), size=(5000, len(ids))))
        n += len(ids)
        for arm in arms:
            name = "wide.alone" if arm == "fixed" else arm
            values = np.array(src["scores"][name])
            cut = values[:16].max()
            assert list(records[p, arm, "warm"]) == ids[:10]
            assert list(records[p, arm, "forward"]) == ids
            assert list(records[p, arm, "reverse"]) == ids[::-1]
            for i in order:
                row = rows[i]
                rid = row["id"]
                a, b = [records[p, arm, k][rid] for k in ("forward", "reverse")]
                assert a["score"] == b["score"] and abs(values[i] - a["score"]) < 1e-11
                assert a["second"] == b["second"] == (arm not in ("fixed", "stop") and src["gate"][i])
                assert a["alert"] == b["alert"] == (values[i] > cut)
                data[arm].append([a["ms"], b["ms"], a["alert"], row["label"], row["tiny"], a["second"]])
            costs = np.array(data[arm][-len(ids) :])[:, :2].ravel()
            product_rows.append(dict(product=p, arm=arm, **stat(costs)))
    assert n == 506
    table("products.csv", product_rows)
    boots = np.concatenate(bs, axis=1)
    agg, draws = {}, {}
    for arm, items in data.items():
        arr = np.asarray(items)
        ms = arr[:, :2]
        alert, positive, tiny, called = arr[:, 2:].astype(bool).T
        z = agg[arm] = dict(
            total=stat(ms.ravel()),
            normal=stat(ms[~positive].ravel()),
            positive=stat(ms[positive].ravel()),
            tiny_time=stat(ms[tiny].ravel()),
            first=stat(ms[:, 0]),
            second=stat(ms[:, 1]),
            micro=int(alert[tiny].sum()),
            fp=int(alert[~positive].sum()),
            tp=int(alert[positive].sum()),
            called=int(called.sum()),
        )
        if called.any():
            z.update(skipped=stat(ms[~called].ravel()), triggered=stat(ms[called].ravel()))
        assert abs(z["total"]["mean_ms"] - runs["arms"][arm]["mean_ms"]) < 1e-8
        ref = readers["total"]["wide.alone" if arm == "fixed" else arm]
        assert all(z[k] == ref[k] for k in ("micro", "fp", "tp"))
        print(
            arm,
            z["micro"],
            z["fp"],
            z["called"],
            *[round(z[k]["mean_ms"], 3) for k in ("total", "normal", "positive", "first", "second")],
            round(z["total"]["p95_ms"], 3)
        )
        # Include both passes for each sampled item, not independently sampled requests.
        samples = ms[boots].reshape(len(boots), -1)
        draws[arm] = np.stack((samples.mean(1), np.percentile(samples, 95, axis=1)))
    contrasts = {}
    for arm in arms:
        contrasts[arm] = {}
        for other in arms:
            delta = draws[arm] - draws[other]
            contrasts[arm][other] = np.quantile(delta, [0.025, 0.975], axis=1).T.tolist()
    save(
        "summary.json", dict(values=agg, paired=contrasts, columns=["mean_ms", "p95_ms"], samples=len(checks))
    )


if __name__ == "__main__":
    main()
