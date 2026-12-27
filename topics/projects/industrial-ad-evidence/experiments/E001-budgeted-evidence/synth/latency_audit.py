"""D17. Pair timed scores with reference predictions, alerts and object costs."""

import json
from collections import defaultdict
import numpy as np

from common import OUT, PRODUCTS, EXPAND, parent_file, read_jsonl, save
from evidence.verify import groups
from bias.pair_score import summary
from timing import stat

TRANSLATE = {
    "stop": "stop",
    "b20_672": "b20.2.alone",
    "b20.high": "b20.2.high",
    "mix.high": "mix.2.high",
    "mix.always": "mix.2.always",
    "dense.alone": "b20.6.alone",
}


def main():
    prior, trial = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    plan = json.loads(parent_file(trial, "plan.json").read_text())
    measured = json.loads(parent_file(trial, "summary.json").read_text())
    events = read_jsonl(parent_file(trial, "latency.jsonl"))
    trace = json.loads(parent_file(trial, "occupancy.json").read_text())["samples"]
    assert trace and all(not s.get("foreign") and not s.get("error") for s in trace)
    assert measured["n"] == 506 and not measured["probe"]
    products = PRODUCTS + EXPAND
    arms = plan["arms"]
    rows, verify, labels, fitted = {}, {}, {}, {}
    scores = json.loads(parent_file(prior, "summary.json").read_text())["products"]
    for p in products:
        seq, h, g, _ = groups(p)
        check = json.loads(parent_file(prior, p + ".json").read_text())
        assert [r["id"] for r in seq + h] == check["ids"]
        if "b20.6.near" in arms:
            low = np.array(check["scores"]["stop"])
            high = np.array(check["scores"]["b20.6.always"])
            close = abs(low - low[:16].max()) <= 1
            vals = np.where(close, high, low)
            check["scores"]["b20.6.near"] = vals
            scores[p]["b20.6.near"] = summary(vals[: len(seq)], vals[len(seq) :], **g)
        for i, r in enumerate(seq):
            if r["role"] != "dev":
                continue
            rid = r["id"]
            rows[rid] = p
            verify[rid] = {arm: check["scores"][TRANSLATE.get(arm, arm)][i] for arm in arms}
            fitted[rid] = {arm: scores[p][TRANSLATE.get(arm, arm)]["cut"] for arm in arms}
            labels[rid] = [r["label"], r["tiny"]]
    ids = plan["ids"]
    assert len(rows) == len(ids) == len(set(ids)) == 506 and set(ids) == set(rows)
    mat = defaultdict(dict)
    for r in events:
        rid, arm, stage = r["id"], r["arm"], r["stage"]
        assert r["product"] == rows[rid] and r["k"] == 0
        score, target, cut = r["score"], verify[rid][arm], fitted[rid][arm]
        assert abs(score - target) < 1e-11 and (score > cut) == (target > cut)
        expected = arm.endswith(".always") or (arm.endswith(".high") and verify[rid]["stop"] > 1)
        if arm.endswith(".near"):
            expected = abs(verify[rid]["stop"] - fitted[rid]["stop"]) <= 1
        assert r["second"] == expected
        assert rid not in mat[arm, stage]
        mat[arm, stage][rid] = r
    y, tiny = np.array([labels[r] for r in ids], dtype=bool).T
    assert (y.sum(), tiny.sum()) == (275, 213)
    aggregate, paired, decisions = {}, {}, {}
    costs = {}
    for arm in arms:
        assert list(mat[arm, "warmup"]) == ids[:10]
        assert list(mat[arm, "forward"]) == ids and list(mat[arm, "reverse"]) == ids[::-1]
        entries = [mat[arm, "forward"][rid] for rid in ids]
        alerts = np.array([r["score"] > fitted[r["id"]][arm] for r in entries])
        call = np.array([r["second"] for r in entries])
        observed = dict(micro=int(alerts[tiny].sum()), tp=int(alerts[y].sum()), fp=int(alerts[~y].sum()))
        for k, x in observed.items():
            assert x == sum(scores[p][TRANSLATE.get(arm, arm)][k] for p in products)
        decisions[arm] = dict(
            **observed,
            second=int(call.sum()),
            normal_calls=int(call[~y].sum()),
            pos_calls=int(call[y].sum()),
            tiny_calls=int(call[tiny].sum())
        )
        ms = costs[arm] = np.array([[mat[arm, s][r]["ms"] for r in ids] for s in ("forward", "reverse")])
        assert abs(ms.mean() - measured["arms"][arm]["mean_ms"]) < 1e-8
        aggregate[arm] = dict(
            overall=stat(ms.ravel()),
            forward=stat(ms[0]),
            reverse=stat(ms[1]),
            normal=stat(ms[:, ~y].ravel()),
            positive=stat(ms[:, y].ravel()),
            tiny=stat(ms[:, tiny].ravel()),
        )
        if call.any() and not call.all():
            aggregate[arm].update(triggered=stat(ms[:, call].ravel()), skipped=stat(ms[:, ~call].ravel()))
        v = aggregate[arm]
        print(
            arm,
            decisions[arm],
            *[
                round(v[k]["mean_ms"], 3)
                for k in ("overall", "forward", "reverse", "normal", "positive", "tiny")
            ],
            round(v["overall"]["p95_ms"], 3)
        )
    if "b20.6.near" in arms:
        effects = {}

        def arm_data(k):
            name = "b20.6." + k
            calls = np.array([mat[name, "forward"][r]["second"] for r in ids])
            alert = np.array([mat[name, "forward"][r]["score"] > fitted[r][name] for r in ids])
            return calls, alert

        near, nverb = arm_data("near")
        high, hverb = arm_data("high")
        for key, take in (("positive", y), ("tiny", tiny), ("normal", ~y)):
            effects[key] = dict(
                extra_calls=int((near & ~high & take).sum()),
                saved_calls=int((high & ~near & take).sum()),
                new_alerts=int((nverb & ~hverb & take).sum()),
                lost_alerts=int((hverb & ~nverb & take).sum()),
            )
        print("boundary", effects)
        save("boundary-effect.json", effects)
    if "dense.alone" in arms:
        assert all(
            mat["dense.alone", "forward"][r]["score"] == mat["b20.6.alone", "forward"][r]["score"]
            for r in ids
        )
    # Resample unique workpieces within product. Forward/reverse share their draw.
    rng = np.random.default_rng(32749)
    order = []
    for p in products:
        items = [i for i, r in enumerate(ids) if rows[r] == p]
        order.append(rng.choice(items, size=(5000, len(items))))
    boot = np.concatenate(order, axis=1)
    for arm in arms:
        paired[arm] = {}
        for other in arms:
            d = costs[arm].mean(0) - costs[other].mean(0)
            paired[arm][other] = [float(d.mean()), *np.quantile(d[boot].mean(1), [0.025, 0.975]).tolist()]
    save(
        "summary.json",
        dict(
            arms=aggregate,
            decisions=decisions,
            paired_ms=paired,
            occupancy=len(trace),
            products=products,
            measured=measured["arms"],
        ),
    )


if __name__ == "__main__":
    main()
