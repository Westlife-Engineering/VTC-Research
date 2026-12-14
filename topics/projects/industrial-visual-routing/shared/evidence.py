"""Post-inference contract. Independent reads by identity, no row-number joins."""

from __future__ import annotations
import gzip, json, os, math
from collections import defaultdict, Counter
from shared.jobs import *


def idrun(tag):
    return R / (R / (tag + "-id")).read_text().strip()


def parentruns():
    return [R / k for k in os.environ["PARENTS"].split(",")]


def raw_rows(path):
    with gzip.open(path, "rt") as fp:
        for line in fp:
            yield json.loads(line)


def verify_config(run):
    cfg = load(run / "config.json")
    sig = digest(run / "config.json")
    ok = load(run / "complete.json")
    assert ok["config"] == sig
    assert cfg["run_id"] == run.name and cfg["model"] == REV[cfg["scale"]]
    for f, h in cfg["files"].items():
        assert digest(R / f) == h
    for f, h in cfg["code"].items():
        assert digest(run / "snapshot" / f) == h
    assert cfg["arms"] == {l: spec(l).dump() for l in cfg["arms"]}
    return cfg


def tasks(run, only=None):
    cfg = verify_config(run)
    sig = digest(run / "config.json")
    done = load(run / "complete.json")
    markers = {t["key"]: t["sha"] for t in done["shards"]}
    assert len(markers) == len(done["shards"]) == len(cfg["jobs"])
    assert set(markers) == {t["name"] for t in cfg["jobs"]}
    for t in cfg["jobs"]:
        if only and t["source"] != only:
            continue
        name = t["name"]
        raw = run / "outputs" / (name + ".jsonl.gz")
        end = run / "outputs" / (name + ".done")
        assert digest(end) == markers[name]
        m = load(end)
        assert sig == m["config"] and digest(raw) == m["sha"] and raw.stat().st_size == m["bytes"]
        assert m["count"] == t["predictions"]
        yield t, raw


def parity(run):
    cfg = verify_config(run)
    nl = {"7B": 28, "3B": 36}[cfg["scale"]]
    out = []
    for j, f in tasks(run):
        rows = list(raw_rows(f))
        assert j["parity"] and [(v["id"], v["arm"]) for v in rows] == [
            (i, a) for i in j["ids"] for a in j["labels"]
        ]
        for r in rows:
            assert r["source"] == j["source"] and r["first"] == r["ref"] == r["actual_ids"][0]
            assert (
                len(r["teacher_diffs"]) == 8
                and max(r["teacher_diffs"]) == 0
                and r["max_logit_diff"] == 0
            )
            assert r["equal_kv_layers"] == len(r["layer_lengths"]) == nl
            out.append(r)
    assert len({(a["id"], a["source"], a["arm"]) for a in out}) == len(out)
    return out


def check_prediction(r, s, scale, query):
    a = spec(r["arm"])
    m = r["mapping"]
    assert (
        r["image"] == s["sha256"]
        and r["group_id"] == s["group_id"]
        and r["gold"] == field(s)
        and r["split"] == s["split"]
    )
    if s["source"] == "TRODO":
        assert r["numeric"] == s["numeric"]
    assert r["source"] == s["source"] and r["scale"] == scale
    assert (a.k, a.n) == (r["k"], r["n"])
    sel = r["selected"]
    assert sorted(set(sel)) == sel and len(sel) == a.k and 0 <= sel[0] <= sel[-1] < a.n
    if a.mode in ("V", "Q", "N") and not a.swap:
        assert sorted(r["selection_order"]) == sel
    if a.mode == "Q":
        if a.text == "shuffle":
            assert r["shuffled_id"] == query["shuffled_id"]
        assert r["query_ids"] == query["shuffled_ids" if a.text == "shuffle" else "ids"]
    if a.depth == 1:
        assert len(r["erc"]) == a.n
        if a.mode != "A":
            q = r["region_budgets"]
            assert len(q) == a.grid * a.grid and min(q) >= 1 and sum(q) == a.k
    t = m["input_ids"]
    full = len(t)
    remaining = full - a.n + a.k
    assert m["grid"] == [[1, a.side // 14, a.side // 14]] and t.count(151655) == a.n
    assert t.count(151652) == t.count(151653) == 1
    if a.geometry != "wrong":
        assert m["original"] == s["size"]
    else:
        assert m["wrong_id"] == s["wrong_id"]
    if a.mode == "D":
        assert r["position_hash"] == m["position_hash"]
    nl = {"7B": 28, "3B": 36}[scale]
    assert r["layer_lengths"] == [full] * a.depth + [remaining] * (nl - a.depth)
    assert r["kv_shape"][2] == remaining and r["kv_bytes"] == math.prod(r["kv_shape"]) * nl * 4
    assert r["first_id"] == r["generated_ids"][0] and 0 <= r["nt"] <= len(r["generated_ids"])
    if s["source"] in IND or s["source"] == "OCRBench":
        assert r["stop"] in ("eos", "limit") and len(r["generated_ids"]) == r["nt"]
        assert (r["generated_ids"][-1] in (151643, 151645)) == (r["stop"] == "eos")
        if r["stop"] == "limit":
            assert r["nt"] == (128 if s["source"] in PUBLIC else 32)


def verify_pair(s, pairs):
    bykey = {}
    for l, r in pairs.items():
        a = spec(l)
        m = r["mapping"]
        assert bykey.setdefault(a.key, m) == m
        if a.depth == 1 and "C" in pairs:
            assert pairs["C"]["erc"] == r["erc"]
        if a.mode in ("L", "R") and a.depth == 1:
            c = "C" + ("" if a.k == 192 else str(a.k))
            assert r["region_budgets"] == pairs[c]["region_budgets"]
        if a.mode in ("UD", "LD"):
            alt = pairs[l[0] + "P" + l[2:]]
            assert all(r[k] == alt[k] for k in ("blocks", "focus", "selected", "position_hash"))
            assert len(r["focus"]) == 16 * len(r["blocks"]) and r["background"] == a.k - len(r["focus"])
        if a.swap == "target":
            alt = pairs[l[0] + "random"]
            assert (
                r["removed"] == alt["removed"]
                and len(r["added"]) == len(alt["added"]) == r["eligible"] <= 8
            )
            assert s["split"] == "dev"
        if a.compact:
            orig = pairs[l.replace("compact", "")]
            assert r["selected"] == orig["selected"] and r["position_hash"] != orig["position_hash"]


def groups(run, d, do_check=True):
    cfg = verify_config(run)
    split = next(t["split"] for t in cfg["jobs"] if t["source"] == d)
    rows = prepared(d, split)
    if split in ("probe", "pilot"):
        controls(rows)
    table = {r["id"]: r for r in rows}
    assert len(table) == len(rows)
    text = load(R / "inputs" / (cfg["scale"] + "-texts.json"))
    queries = {r["id"]: r for r in text["texts"][d]}
    del text
    seen = set()
    for job, path in tasks(run, d):
        stream = raw_rows(path)
        n = 0
        for sid in job["ids"]:
            s = table[sid]
            assert (
                sid not in seen
                and int(shash(s["group_id"])[:16], 16) % job["num_shards"] == job["shard"]
            )
            seen.add(sid)
            pairs = {}
            for l in arms_for(s, job["labels"]):
                r = next(stream)
                assert r["id"] == sid and r["arm"] == l and l not in pairs
                if do_check:
                    check_prediction(r, s, cfg["scale"], queries[sid])
                n += 1
                pairs[l] = r
            if do_check:
                verify_pair(s, pairs)
            yield s, pairs
        assert next(stream, None) is None and n == job["predictions"]
    assert seen == set(table)
