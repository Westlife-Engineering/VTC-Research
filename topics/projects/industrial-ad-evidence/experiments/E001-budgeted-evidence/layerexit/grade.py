"""PC03a. Recompute transitions from the frozen question IDs and generated text."""
from itertools import product
from pathlib import Path

import numpy as np

from common import OUT, parent_file, read_jsonl, save
from layerexit.service import ARMS, PLAN, STOPS, lock_plan
from multitask.grade import ALL, TASK, item
from multitask.panel import panel
from scorecard import parents, read, table

PAIRS = (("full", "full27"), ("full", "mean"), ("mean", "mean27"),
         ("full27", "mean"), ("full", "mean27"))


def review(ids):
    run = ids[3]
    h = read(run)
    assert h["plan"] == PLAN and h["inputs"][:3] == ids[:3]
    jobs = panel(ids[0], "pilot")
    data = read_jsonl(parent_file(run, "answers.jsonl"))
    by = {}
    metrics = {}
    for (i, a), r in zip(product(range(24), ARMS), data, strict=True):
        job = jobs[i]
        questions = job["questions"]
        assert (i, a) == (r["i"], r["arm"])
        assert job["id"] == r["id"] and r["qid"] == [q["id"] for q in questions]
        u = r["output"]
        assert u["calls"] == max(map(len, u["tokens"])) <= 8
        n = max(u["text"])+u["k"]
        assert u["depth"] == ARMS[a][1] and u["k"] == (196 if a.startswith("full") else 49)
        lengths = [n]*u["depth"]+[n-u["k"]]*(36-u["depth"])
        assert r["trace"] == [[m if not t else 1, m+t] for t in range(u["calls"]) for m in lengths]
        values = []
        for q, tok, raw, scores in zip(questions, u["tokens"], u["raw"], r["scores"], strict=True):
            task = TASK[q["task"]]
            if task == "ad":
                task += ".bad" if job["status"] == "abnormal" else ".good"
            ans = dict(tokens=tok, raw=raw, scores=scores, stop="eos" if tok[-1] in STOPS else "cap")
            values.append(dict(task=task, **item(q, ans, h["tokens"])))
        metrics[i, a] = values
        by[i, a] = r
    return by, metrics


def score(ids):
    by, metrics = review(ids)
    quality = []
    for a in ARMS:
        gs = [metrics[i, a] for i in range(24)]
        xs = sum(gs, [])
        oo = [by[i, a] for i in range(24) if by[i, a]["oracle"]]
        checks = {}
        if oo:
            assert len(oo) == 24
            checks = dict(oracle_max_error=max(abs(np.array(r["scores"])-r["oracle"]["scores"]).max() for r in oo),
                          oracle_changed_sequences=sum(x != y for r in oo for x, y in
                              zip(r["output"]["tokens"], r["oracle"]["tokens"], strict=True)))
        quality.append(dict(arm=a, n=len(xs), correct=sum(x["hit"] for x in xs),
                            complete=sum(all(x["hit"] for x in g) for g in gs),
                            valid=sum(x["valid"] for x in xs), cap=sum(x["limit"] for x in xs),
                            **{t:sum(x["hit"] for x in xs if x["task"] == t) for t in ALL},
                            false_alarm=sum(x["valid"] and not x["hit"] for x in xs if x["task"]=="ad.good"),
                            **checks))
    changes = []
    for a, b in PAIRS:
        pairs = [(v, w) for i in range(24) for v, w in zip(metrics[i, a], metrics[i, b], strict=True)]
        for t in ("all", *ALL):
            sub = [(v, w) for v, w in pairs if t == "all" or v["task"] == t]
            diffs = [w["hit"]-v["hit"] for v, w in sub]
            changes.append(dict(base=a, arm=b, task=t, n=len(sub), gain=diffs.count(1), loss=diffs.count(-1),
                                changed=sum(v["resp"] != w["resp"] for v, w in sub)))
    table("quality.csv", quality)
    table("changes.csv", changes)
    return by


if __name__ == "__main__":
    lock_plan()
    ids = parents()
    by = score(ids)
    print((OUT/"quality.csv").read_text())
    save("summary.json", dict(inputs=ids, plan=PLAN, requests=len(by)))
