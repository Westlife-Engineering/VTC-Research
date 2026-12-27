"""PC03. Reconcile all outputs, elapsed times and real per-layer lengths."""
import numpy as np

from common import OUT, parent_file, read_jsonl, save, sha
from layerexit.grade import PAIRS, score
from layerexit.service import ARMS, PLAN, lock_plan, stages
from multitask.panel import panel
from multitask.vqa import parse
from scorecard import parents, read, table
from timing import stat

PASSES = ("f1", "r1", "f2", "r2")


def check_wall(ids, by):
    t = ids[5]
    h = read(t)
    assert h["inputs"] == ids[:5] and h["plan"] == PLAN
    cfg = read(t, "config.json")
    gpu = cfg["hardware"]
    assert gpu["uuid"] == h["card"] and "2080 Ti" in gpu["name"] and "," not in h["card"]
    smi = read(t, "occupancy.json")
    obs = smi["samples"]
    assert len(obs) == h["observations"] > 1
    for v in obs:
        assert v["state"].split(",")[0] == h["card"] and not v["foreign"]
        assert int(v["processes"].split(",")[0]) == smi["pid"]
    logs = {}
    rows = read_jsonl(parent_file(t, "latency.jsonl"))
    assert h["total"] == len(rows) == 424
    for j, (event, r) in enumerate(zip(stages(), rows, strict=True)):
        p, i, a = event
        assert (r["phase"], r["i"], r["arm"]) == event and r["j"] == j
        assert r["ns"] > 0 and r["ok"] and 0 < r["peak_mib"] <= r["reserved_mib"]
        assert all(r[k] == by[i, a][k] for k in ("id", "qid", "output"))
        if p != "warm":
            logs[event] = r
    assert len(logs) == 384
    details = dict(gpu=gpu, samples=len(obs), max_gap_s=max(np.diff([o["time"] for o in obs])),
                   measured=len(logs), warm=len(rows)-len(logs), mismatches=0)
    return logs, details


def aggregate(by, logs):
    times, passes, pairs, lengths = [], [], [], []
    data = {}
    for a in ARMS:
        x = np.array([[logs[p, i, a]["ns"] for p in PASSES] for i in range(24)])*1e-6
        data[a] = x
        for j, p in enumerate(PASSES):
            passes.append(dict(arm=a, phase=p, **stat(x[:, j])))
        group = [by[i, a] for i in range(24)]
        us = [r["output"] for r in group]
        peaks = [r for r in logs.values() if r["arm"] == a]
        times.append(dict(arm=a, **stat(x.ravel()), peak_mib=max(r["peak_mib"] for r in peaks),
                          reserved_mib=max(r["reserved_mib"] for r in peaks)))
        # FP16 × 2 KV heads × 128 × (K,V) == 1024 B per padded row per layer.
        rows = [len(u["text"])*sum(y[0] for y in r["trace"][:36]) for r, u in zip(group, us, strict=True)]
        assert all(r["kv_bytes"] == n*1024 for r, n in zip(group, rows, strict=True))
        lengths.append(dict(arm=a, k=us[0]["k"], depth=us[0]["depth"], text=sum(sum(u["text"]) for u in us),
                            input_rows=sum(sum(u["text"])+len(u["text"])*u["k"] for u in us),
                            visual_row_layers=sum(len(u["text"])*u["k"]*u["depth"] for u in us),
                            padded_row_layers=sum(rows), max_prefill_kv_mib=max(rows)/1024,
                            generated=sum(len(v) for u in us for v in u["tokens"]),
                            calls=sum(u["calls"] for u in us), max_output=max(u["calls"] for u in us)))
    for a, b in PAIRS:
        def match(i):
            return by[i, a]["output"]["calls"] == by[i, b]["output"]["calls"]
        same = np.array([match(i) for i in range(24)])
        identical = np.array([by[i, a]["output"]["tokens"] == by[i, b]["output"]["tokens"] for i in range(24)])
        for name, keep in [("all", np.ones(24, bool)), ("equal_calls", same), ("other", ~same), ("exact_sequences", identical)]:
            if not keep.any() or (name == "equal_calls" and same.all()):
                continue
            base, arm = data[a][keep], data[b][keep]
            diff = base-arm
            pairs.append(dict(base=a, arm=b, subset=name, images=len(diff),
                              base_ms=base.mean(), arm_ms=arm.mean(), saved_ms=diff.mean(),
                              saved_percent=100*diff.mean()/base.mean(), faster_images=int((diff.mean(1)>0).sum()),
                              faster_in_every_pass=int((diff>0).all(1).sum()),
                              **dict(zip(PASSES, diff.mean(0), strict=True))))
    for file, rows in (("timing", times), ("passes", passes), ("pairs", pairs), ("lengths", lengths)):
        table(file+".csv", rows)


def generation(ids, by):
    jobs = panel(ids[0], "pilot")
    out = []
    for a, b in (("full", "full27"), ("mean", "mean27")):
        for src in ("uncut", "masked"):
            changes, options, max_error = 0, 0, 0
            for i in range(24):
                ref = by[i, a]["output"] if src == "uncut" else by[i, b]["oracle"]
                test = by[i, b]["output"]
                scores = by[i, a]["scores"] if src == "uncut" else ref["scores"]
                max_error = max(max_error, abs(np.array(by[i, b]["scores"])-scores).max())
                for j, q in enumerate(jobs[i]["questions"]):
                    changes += ref["tokens"][j] != test["tokens"][j]
                    n = len(q["options"])
                    options += parse(ref["raw"][j], n) != parse(test["raw"][j], n)
            out.append(dict(arm=b, reference=src, changed_sequences=changes, changed_answers=options,
                            max_candidate_difference=max_error))
    table("generation.csv", out)


def main():
    lock_plan()
    ids = parents()
    for rid in ids[3:7]:
        assert sha(parent_file(rid, "plan.md").read_bytes()) == PLAN
    by = score(ids)
    for key in ("quality.csv", "changes.csv"):
        assert parent_file(ids[4], key).read_bytes() == (OUT/key).read_bytes()
    logs, checks = check_wall(ids, by)
    aggregate(by, logs)
    generation(ids, by)
    probe = read(ids[6])
    assert probe["inputs"] == ids[:6] and probe["plan"] == PLAN
    assert len(probe["ops"]) == 8
    assert {(r["batch"], r["arm"]) for r in probe["ops"]} == {(b,a) for b in (4,5) for a in ARMS}
    table("sdpa.csv", probe["ops"])
    save("summary.json", dict(inputs=ids, plan=PLAN, **checks))


if __name__ == "__main__":
    main()
