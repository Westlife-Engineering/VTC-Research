"""PA. Paired decisions, switched answers, reconstruction and option margins."""
from itertools import combinations
import sys

import numpy as np

from common import expired, parent_file, read_jsonl, save
from multitask.grade import TASK, ALL, item
from multitask.panel import panel, key
from multitask.release import SOURCES
from rankwidth.score import paired, joint, task_summary
from referencecodec.bank import product
from referencecodec.codec import ARMS, REST
from scorecard import parents, read, table, metric, dump_metrics


def collect(ids, part):
    root = read(ids[0])
    active = tuple(root["arms"])
    assert active == (REST if part == "rest" else ARMS)
    actual = set()
    groups, questions = set(), set()
    data, catalogs = [], {}
    costs = {r["arm"]:r for r in read(root["bank"])["costs"] if r["d"] == root["width"]}
    costs["global_basis"] = costs["basis"]
    costs["solo19"] = dict(packet=85272, used=85272, shared=0)
    for uid in ids:
        expired()
        h = read(uid)
        for k in ("bank","model","width","panel","lock","tokens","arms"):
            assert h[k] == root[k]
        assert h["side"] == 392 and h["cap"] == 8 and tuple(h["arms"]) == active
        jobs = panel(h["panel"],h["part"],h["sources"])
        assert h["n"] == len(jobs) and h["questions"] == sum(len(r["questions"]) for r in jobs)
        assert h["calls"] == len(jobs)*(len(active)-1)+1
        for k, v in h["catalog"].items():
            assert catalogs.setdefault(k,v) == v
        rows = read_jsonl(parent_file(uid,"answers.jsonl"))
        base = read_jsonl(parent_file(h["anchor"],"answers.jsonl"))
        for r, p, old in zip(jobs, rows, base, strict=True):
            assert r["id"] == p["id"] == old["id"] and r["sha256"] == p["image"] == old["image"]
            assert p["template"] == old["template"] and p["questions"] == [q["id"] for q in r["questions"]]
            assert p["image"] not in actual and key(r) not in groups
            actual.add(p["image"])
            groups.add(key(r))
            assert p["product"] == product(r) and tuple(p["arms"]) == active
            for a, z in p["arms"].items():
                assert z["k"] == 196 and len(z["answers"]) == len(r["questions"])
                assert z["scalars"]*2 == z["bytes"] and np.isfinite(z["error"])
                if a == "full":
                    assert z["error"] == 0 and z["answers"] == old["arms"][a]["answers"]
                    assert z["bytes"] == 2*196*h["width"]
                else:
                    assert (z["bytes"],z["used"],z["shared"]) == tuple(costs[a][c] for c in ("packet","used","shared"))
            out = []
            for i, q in enumerate(r["questions"]):
                assert q["id"] not in questions
                questions.add(q["id"])
                t = TASK[q["task"]]
                if t == "ad":
                    t += ".bad" if r["status"] == "abnormal" else ".good"
                out.append((t,{a:item(q,z["answers"][i],h["tokens"]) for a,z in p["arms"].items()}))
            data.append((r,p,out))
    expected = panel(root["panel"],part)
    assert actual == {r["sha256"] for r in expected}
    assert questions == {q["id"] for r in expected for q in r["questions"]}
    return data


def main():
    part, = sys.argv[1:]
    ids = parents()
    data = collect(ids, part)
    active = tuple(read(ids[0])["arms"])
    summaries, comparisons = [], []
    for src in ("all", *SOURCES):
        g = [u for u in data if src == "all" or u[0]["source"] == src]
        for a in active:
            j = joint(g, a)
            t = task_summary(g,"all",a)
            assert t["correct"] == j["correct"]
            summaries.append(dict(source=src, **j, up=t["gain"], down=t["loss"], changed=t["changed"], mae=t["mae"]))
        for b,a in combinations(active[1:],2):
            comparisons.append(dict(source=src, **paired(g, a, b)))
    table("summary.csv", summaries)
    table("pairs.csv", comparisons)
    table("tasks.csv", [task_summary(data,t,a) for t in ("all","abnormal","normal",*ALL) for a in active])
    dump_metrics([metric("mmad.pa."+part,"mmad",a["arm"],"correct",a["correct"],"questions","summary.csv")
                  for a in summaries if a["source"] == "all"])
    save("summary.json", dict(inputs=ids, part=part, n=len(data), questions=sum(len(o) for r,p,o in data)))


if __name__ == "__main__":
    main()
