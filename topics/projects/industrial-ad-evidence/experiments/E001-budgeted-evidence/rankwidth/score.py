"""OW. Paired transitions in generated answers and in gold-vs-best-other margins."""
from itertools import combinations
import sys

import numpy as np

from common import expired, parent_file, read_jsonl, save
from multitask.grade import ALL, TASK, bootstrap, item
from multitask.panel import key, panel
from rankwidth.codec import ARMS
from scorecard import dump_metrics, metric, parents, read, table


def collect(inputs, part):
    data = []
    qs, images, groups = set(), set(), set()
    first = read(inputs[0])
    for rid in inputs:
        expired()
        h = read(rid)
        for k in ("panel", "lock", "width", "model", "tokens"):
            assert h[k] == first[k]
        expected_arms = ("full", "mean", "rank") if (h["model"], h["part"]) == ("7B", "rest") else ARMS
        assert tuple(h["arms"]) == expected_arms and h["side"] == 392 and h["cap"] == 8
        records = read_jsonl(parent_file(rid, "answers.jsonl"))
        jobs = panel(h["panel"], h["part"], h["sources"])
        assert h["n"] == len(records) == len(jobs)
        assert h["questions"] == sum(len(r["questions"]) for r in jobs)
        assert h["calls"] == sum(not x["reuse"] for d in records for x in d["arms"].values())
        d = h["width"]
        rank = 49 * d // (196 + d)
        for r, p in zip(jobs, records, strict=True):
            assert r["id"] == p["id"] and r["sha256"] == p["image"]
            assert p["questions"] == [q["id"] for q in r["questions"]]
            assert key(r) not in groups and p["image"] not in images
            groups.add(key(r))
            images.add(p["image"])
            arms = p["arms"]
            assert tuple(arms) == expected_arms
            for a, x in arms.items():
                assert x["k"] == (49 if a == "mean" else 196)
                assert x["scalars"] == {"rank": rank * (196 + d), "full": 196 * d}.get(a, 49 * d)
                assert len(x["answers"]) == len(r["questions"]) and np.isfinite(x["error"])
                assert not x["reuse"] or a in ("full", "mean")
            if "repeat" in arms:
                assert arms["mean"]["code"] == arms["repeat"]["code"]
                assert arms["mean"]["error"] == arms["repeat"]["error"]
            assert arms["full"]["error"] == 0
            out = []
            for i, q in enumerate(r["questions"]):
                assert q["id"] not in qs
                qs.add(q["id"])
                task = TASK[q["task"]]
                if task == "ad":
                    task += ".bad" if r["status"] == "abnormal" else ".good"
                by = {a: item(q, x["answers"][i], h["tokens"]) for a, x in arms.items()}
                out.append((task, by))
            data.append((r, p, out))
    expected = panel(first["panel"], part)
    assert images == {r["sha256"] for r in expected}
    assert qs == {q["id"] for r in expected for q in r["questions"]}
    return first["model"], data


def task_summary(data, task, a):
    values = [v for r, _, o in data for t, v in o if task in ("all", r["status"], t)]
    x = [v[a] for v in values]
    full = [v["full"] for v in values]
    delta = np.array([z["margin"] - b["margin"] for z, b in zip(x, full)])
    return dict(task=task, arm=a, n=len(x), correct=sum(z["hit"] for z in x),
                gain=sum(z["hit"] > b["hit"] for z, b in zip(x, full)),
                loss=sum(z["hit"] < b["hit"] for z, b in zip(x, full)),
                changed=sum(z["resp"] != b["resp"] for z, b in zip(x, full)),
                tight=sum(abs(b["margin"]) <= .25 for b in full),
                tight_changed=sum(abs(b["margin"]) <= .25 and z["resp"] != b["resp"] for z, b in zip(x, full)),
                margin=np.mean([z["margin"] for z in x]), shift=delta.mean(), mae=np.abs(delta).mean(),
                **{k: sum(z[k] for z in x) for k in ("valid", "limit", "strict", "tie")})


def paired(data, a, b):
    # a and b use the same ceiling. Preserve both answer switches and movement toward full.
    err = np.array([p["arms"][a]["error"] - p["arms"][b]["error"] for _, p, _ in data])
    rows = [(v[a], v[b], v["full"]) for _, _, o in data for _, v in o]
    hit = np.array([x["hit"] - y["hit"] for x, y, f in rows])
    agree = np.array([int(x["resp"] == f["resp"]) - int(y["resp"] == f["resp"]) for x, y, f in rows])
    mae = np.array([abs(x["margin"] - f["margin"]) - abs(y["margin"] - f["margin"]) for x, y, f in rows])
    return dict(a=a, b=b, images=len(data), n=len(rows), lower_error=(err < 0).sum(), higher_error=(err > 0).sum(),
                gain=(hit > 0).sum(), loss=(hit < 0).sum(), closer_answer=(agree > 0).sum(),
                farther_answer=(agree < 0).sum(), closer_margin=(mae < 0).sum(), farther_margin=(mae > 0).sum(),
                changed=sum(x["resp"] != y["resp"] for x, y, f in rows))


def joint(data, a):
    x = np.array([sum(v[a]["hit"] for _, v in o) for _, _, o in data])
    y = np.array([sum(v["full"]["hit"] for _, v in o) for _, _, o in data])
    n = np.array([len(o) for _, _, o in data])
    rows = [p["arms"][a] for _, p, _ in data]
    err = np.array([z["error"] for z in rows])
    return dict(arm=a, images=len(x), n=n.sum(), correct=x.sum(), complete=(x == n).sum(),
                gain=((x == n) & (y < n)).sum(), loss=((x < n) & (y == n)).sum(), more=(x > y).sum(),
                fewer=(x < y).sum(), mixed=sum(any(v[a]["hit"] > v["full"]["hit"] for _, v in o) and
                                              any(v[a]["hit"] < v["full"]["hit"] for _, v in o)
                                              for _, _, o in data),
                k=rows[0]["k"], scalars=rows[0]["scalars"], error=err.mean(), lo=err.min(), hi=err.max())


def location(model, data, a):
    abnormal = [(r, dict(o)) for r, _, o in data if r["status"] == "abnormal"]
    boot = bootstrap([r["source"] for r, _ in abnormal])
    order = ("loc", "class", "describe", "reason", "ad.bad")
    switches = np.array([[v[t][a]["resp"] != v[t]["full"]["resp"] for t in order] for r, v in abnormal])
    gap = switches[:, 0] - switches[:, 1:].mean(1)
    lo, hi = np.percentile(gap[boot].mean(1), [2.5, 97.5])
    return dict(model=model, arm=a, images=len(abnormal), loc=switches[:, 0].sum(),
                rest=switches[:, 1:].sum(), gap=gap.mean(), low=lo, high=hi)


def main():
    part, = sys.argv[1:]
    model, data = collect(parents(), part)
    active = [a for a in ARMS if all(a in p["arms"] for _, p, _ in data)]
    tasks = [dict(model=model, **task_summary(data, t, a)) for t in ("all", "abnormal", "normal", *ALL) for a in active]
    pairs, images = [], []
    for status in ("all", "abnormal", "normal"):
        g = [d for d in data if status == "all" or d[0]["status"] == status]
        images.extend(dict(model=model, status=status, **joint(g, a)) for a in active)
        pairs.extend(dict(model=model, status=status, **paired(g, b, a)) for a, b in combinations(active[1:], 2))
    table("location.csv", [location(model, data, a) for a in active[1:]])
    table("tasks.csv", tasks)
    table("pairs.csv", pairs)
    table("joint.csv", images)
    dump_metrics([metric("mmad.ow." + part, "mmad", model + "." + row["arm"], "correct", row["correct"],
                         "questions", "tasks.csv") for row in tasks if row["task"] == "all"])
    save("summary.json", dict(model=model, inputs=parents(), scope=part, n=len(data), questions=tasks[0]["n"],
                              max_tail_diff=max(abs(p["arms"]["rank"]["error"] - p["tail"]) for _, p, _ in data)))


if __name__ == "__main__":
    main()
