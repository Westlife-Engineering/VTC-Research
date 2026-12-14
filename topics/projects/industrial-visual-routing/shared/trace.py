"""Locate one scored industrial request by key, with the original shard and receipt."""

from __future__ import annotations
import argparse, sys, json, re, os
from shared.evidence import *
from shared.holdout import check_seal


def path_by_tag(tag):
    assert re.fullmatch("[a-z0-9_-]+", tag)
    path = idrun(tag)
    assert path.parent == R and path.is_dir()
    return path


def checked_output(run, filename):
    out = run / "outputs" / filename
    complete = load(run / "complete.json")
    assert complete["config"] == digest(run / "config.json")
    rec = complete["outputs"]["outputs/" + filename]
    assert out.stat().st_size == rec["bytes"] and digest(out) == rec["sha"]
    return out


def shard(run, job):
    cfg = load(run / "config.json")
    assert cfg["run_id"] == run.name
    marker = run / "outputs" / (job["name"] + ".done")
    p = run / "outputs" / (job["name"] + ".jsonl.gz")
    receipt = load(run / "complete.json")
    (item,) = [s for s in receipt["shards"] if s["key"] == job["name"]]
    assert digest(marker) == item["sha"]
    meta = load(marker)
    assert receipt["config"] == meta["config"] == digest(run / "config.json")
    assert (
        p.stat().st_size == meta["bytes"]
        and digest(p) == meta["sha"]
        and meta["count"] == job["predictions"]
    )
    return p, meta


def resolve(tag, source, sid, arms, full, score=None):
    run = path_by_tag(tag)
    cfg = verify_config(run)
    assert cfg["kind"] in ("test", "cal", "dev", "sdpa_cal", "sdpa_test")
    variant = cfg["backend"] == "sdpa"
    assert cfg["kind"].startswith("sdpa_") == variant
    split = "pilot" if cfg["kind"] == "dev" else cfg["kind"].removeprefix("sdpa_")
    if split != "pilot":
        check_seal()
    samples = prepared(source, split)
    if split == "pilot":
        controls(samples)
    mapping = {s["id"]: s for s in samples}
    if sid is None:
        sid = samples[0]["id"]
    if sid not in mapping:
        raise ValueError("Image not in this split: " + sid)
    s = mapping[sid]
    (job,) = [j for j in cfg["jobs"] if j["source"] == source and sid in j["ids"]]
    path, meta = shard(run, job)
    picked = {}
    for line, r in enumerate(raw_rows(path), 1):
        if r["id"] != sid or r["arm"] not in arms:
            continue
        assert r["arm"] not in picked
        assert (r["image"], r["gold"], r["group_id"], r["source"]) == (
            s["sha256"],
            field(s),
            s["group_id"],
            source,
        )
        info = dict(shard_line=line, consumed_id=r["mapping"].get("wrong_id", sid))
        info["consumed_sha256"] = mapping[info["consumed_id"]]["sha256"]
        for key in (
            "raw",
            "nt",
            "stop",
            "generated_ids",
            "s",
            "yes",
            "no",
            "k",
            "n",
            "kv_shape",
            "kv_bytes",
            "position_hash",
            "layer_lengths",
        ):
            if key in r:
                info[key] = r[key]
        for key in ("grid", "input_hash", "visual_hash", "original", "canvas", "pad", "crop"):
            info[key] = r["mapping"][key]
        if full:
            info["trace"] = r
        picked[r["arm"]] = info
    if set(arms) != picked.keys():
        raise ValueError("Unavailable labels: " + str(set(arms) - picked.keys()))
    output = dict(
        run=run.name,
        revision=cfg["model"],
        backend=cfg["backend"],
        command=cfg["command"],
        path=str(path),
        raw_sha256=meta["sha"],
        config_sha256=meta["config"],
        uuid=meta["uuid"],
        pid=meta["pid"],
        source=source,
        split=s["split"],
        sample=s["id"],
        group=s["group_id"],
        category=s["category"],
        gold=s["gold"],
        numeric=s.get("numeric"),
        prompt=s["prompt"],
        sample_sha256=s["sha256"],
        arms=picked,
    )
    if split != "pilot":
        scored = path_by_tag(score or ("sdscore" + cfg["scale"][0] if variant else "score" + tag))
        slot = 1 if variant and split == "test" else 0
        assert load(scored / "config.json")["parents"][slot] == run.name
        p = checked_output(scored, source + ("-" + split if variant else "") + ".jsonl.gz")
        output["scored"] = str(p)
        evaluated = set()
        for j, raw in enumerate(raw_rows(p), 1):
            r = raw["sdpa"] if variant else raw
            l = r["arm"]
            if l not in picked or r["id"] != sid:
                continue
            assert l not in evaluated
            evaluated.add(l)
            value = picked[l]
            assert r["raw"] == value["raw"] and r["gold"] == s["gold"]
            value["score_line"] = j
            if variant:
                value["backend_difference"] = raw["difference"]
            value["outcome"] = {
                k: r[k]
                for k in (
                    "threshold",
                    "alarm",
                    "at_dense",
                    "natural",
                    "ok",
                    "valid",
                    "prediction",
                    "numeric_ok",
                    "invalid",
                    "edits",
                    "chars",
                    "hits",
                    "coverage",
                    "point_coverage",
                    "all_hit",
                    "hot_share",
                    "fine",
                    "slots",
                )
                if k in r
            }
        assert evaluated == picked.keys()
    return output


def times(evidence, tag):
    run = path_by_tag(tag)
    rec = load(checked_output(run, "summary.json"))
    assert rec["quality_run"] == evidence["run"] and rec["suite"] == "main"
    import csv

    out = []
    with checked_output(run, "decisions.csv").open() as fp:
        for row in csv.DictReader(fp):
            if row["included"] != "1" or row["fixed"] != "0" or row["arm"] not in evidence["arms"]:
                continue
            if row["task"] != ("reading" if evidence["source"] == "TRODO" else "defect"):
                continue
            source = R / row["run"]
            (job,) = [j for j in verify_config(source)["jobs"] if j["name"] == row["job"]]
            p, m = shard(source, job)
            for i, t in enumerate(raw_rows(p), 1):
                if t["id"] != evidence["sample"] or t["fixed"]:
                    continue
                if t["arm"] in evidence["arms"]:
                    assert evidence["arms"][t["arm"]]["generated_ids"] == t["generated_ids"]
                out.append(
                    dict(
                        path=str(p),
                        line=i,
                        pair=row["arm"],
                        **{
                            k: t[k]
                            for k in (
                                "phase",
                                "warm",
                                "order",
                                "arm",
                                "ttft",
                                "decision",
                                "e2e",
                                "tpot",
                                "peak",
                                "reserved",
                                "gpu",
                            )
                            if k in t
                        },
                    )
                )
    evidence["paired_times"] = out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "tag", help="test7, test3, cal7, cal3, dev7b, dev3, sdtest7, sdtest3, sdcal7 or sdcal3"
    )
    parser.add_argument("source", choices=IND)
    parser.add_argument("--id", help="exact sample ID, default first in frozen manifest")
    parser.add_argument("--arms", nargs="+", default=["D", "C"])
    parser.add_argument("--score", help="CPU extraction tag, inferred by default")
    parser.add_argument("--timing", help="optional accepted main timing analysis tag")
    parser.add_argument(
        "--full",
        action="store_true",
        help="include all prompt IDs, selection indices, quota scores and annotations",
    )
    args = parser.parse_args()
    result = resolve(args.tag, args.source, args.id, args.arms, args.full, args.score)
    if args.timing:
        times(result, args.timing)
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
