"""Bind timing to raw quality predictions and literal inputs on a small, fixed cohort."""

from __future__ import annotations
from timing_health import *
from shared.statistics_utils import write
from analysis_core import verified_file
from shared.holdout import config_hash, verify

COMPARE = (
    "source",
    "id",
    "scale",
    "arm",
    "first_id",
    "generated_ids",
    "stop",
    "nt",
    "raw",
    "yes",
    "no",
    "s",
)


def quality_reference(raw, demo=False):
    cfg = verify_config(raw)
    scale = cfg["scale"]
    if demo:
        assert cfg["kind"] == "dev" and scale == "7B"
        names = ["D", "Z", "Z308", "V", "Q", "C"]
        pool = load(SAMPLE)["iso"]
    else:
        assert cfg["kind"] == "test"
        assert cfg["files"]["inputs/industrial-lock.json"] == verify(scale, "test", cfg["jobs"])
        names = labels(scale)
        pool = frozen_cohort()
    targets = [
        r for part, p in pool.items() for r in p["timed"] + (p["warm"][:5] if demo else p["warm"])
    ]
    items = {r["id"]: r for r in targets}
    assert len(items) == len(targets) == (106 if demo else 220)
    indexed = {}
    for d in IND:
        # Read each complete .done receipt, then validate every selected raw record.
        for s, group in groups(raw, d):
            sid = s["id"]
            if sid not in items:
                continue
            row = items[sid]
            assert sid not in indexed
            assert (
                row["source"],
                row["group"],
                row["size"],
                row["truth"],
                row["category"],
                row["sha"],
            ) == (s["source"], s["group_id"], s["size"], s["gold"], s["category"], s["sha256"])
            assert row["sha"] == digest(Path(s["image_path"]))
            result = {}
            for l in names:
                r = group[l]
                assert r["image"] == row["sha"] and r["id"] == sid
                x = {k: r[k] for k in COMPARE if k in r}
                x.update(
                    sha=r["image"],
                    group=s["group_id"],
                    category=s["category"],
                    truth=s["gold"],
                    text=len(r["mapping"]["input_ids"]) - r["n"],
                    index=r["k"],
                    visual=r["n"],
                    cache_prompt=r["kv_bytes"],
                    prefill_shape=r["kv_shape"],
                    prompt_hash=config_hash(r["mapping"]["input_ids"]),
                )
                result[l] = x
            indexed[sid] = result
        print(scale, d, len(indexed), flush=True)
    assert indexed.keys() == items.keys()
    protocol = {
        k: cfg[k]
        for k in (
            "scale",
            "model",
            "model_dir",
            "interpreter",
            "backend",
            "dtype",
            "batch",
            "seed",
            "base",
        )
    }
    return dict(
        raw=raw.name,
        config=digest(raw / "config.json"),
        timing=digest(SAMPLE),
        protocol=protocol,
        demo=demo,
        arms={l: cfg["arms"][l] for l in names},
        cases=indexed,
    )


def validate_trial(r, ref, segments):
    for k in (
        "source",
        "scale",
        "arm",
        "id",
        "sha",
        "text",
        "visual",
        "index",
        "cache_prompt",
        "first_id",
    ):
        assert r[k] == ref[k], (r["id"], r["arm"], k, r[k], ref[k])
    assert r["empty"] == (not r["raw"].strip())
    n = r["fixed"]
    nt = r["nt"]
    ids = r["generated_ids"]
    assert len(ids) == nt >= 1 and r["first_id"] == ids[0]
    prefix = min(nt, ref["nt"])
    assert ids[:prefix] == ref["generated_ids"][:prefix]
    if n:
        assert nt == n and r["stop"] == "fixed"
    else:
        for k in ("nt", "raw", "stop", "generated_ids"):
            assert r[k] == ref[k], (k, r["arm"], r["id"])
    assert 0 < r["ttft"] < r["e2e"] and math.isfinite(r["e2e"])
    assert (r["tpot"] is None and nt == 1) or (
        nt > 1 and 0 < r["tpot"] and r["tpot"] * (nt - 1) <= r["e2e"] - r["ttft"] + 1e-6
    )
    if r["source"] in DEF:
        for k in ("yes", "no", "s"):
            assert math.isfinite(r[k]) and r[k] == ref[k], (r["arm"], r["id"], k, r[k], ref[k])
        assert r["ttft"] <= r["decision"] <= r["e2e"]
    else:
        assert r["source"] == "TRODO" and "decision" not in r
    layers, heads = {"7B": (28, 4), "3B": (36, 2)}[r["scale"]]
    rows = r["index"] + r["text"]
    total = rows + nt - 1
    width = 2 * 2 * heads * 128 * layers
    assert (
        r["rows"] == rows
        and r["kv_shape"] == [1, heads, total, 128]
        and ref["prefill_shape"] == [1, heads, rows, 128]
    )
    assert r["cache_final"] == total * width and r["cache_prompt"] == rows * width
    assert r["reserved"] >= r["peak"] >= r["cache_final"] > 0
    assert r["nvml"] == max(r["before"]["memory"], r["after"]["memory"])
    assert segments == ("wall_parts" in r) == ("event_parts" in r) == ("prefill_shapes" in r)
    if segments:
        assert r["prefill_shapes"] == [ref["prefill_shape"]] * layers
        w = r["wall_parts"]
        for k in ("ttft", "end"):
            assert math.isclose(w[k], r["ttft" if k == "ttft" else "e2e"], abs_tol=1e-6)
        assert abs(w["ttft"] + w["decode"] - w["end"]) <= 1e-5
        assert (
            set(w)
            == set(r["event_parts"])
            == set("process vision routing lm projection decode ttft end".split())
        )
        assert all(math.isfinite(x) for k in ("wall_parts", "event_parts") for x in r[k].values())
        assert min(w.values()) >= 0 and ((w["routing"] == 0) == (r["index"] == r["visual"]))
    return prefix


def read_reference(run, runs):
    ref = load(verified_file(run, "reference.json"))
    assert not ref["demo"] and ref["timing"] == digest(SAMPLE)
    assert digest(R / ref["raw"] / "config.json") == ref["config"]
    for r in runs:
        cfg = load(r / "config.json")
        for k, v in ref["protocol"].items():
            assert cfg[k] == v
        for l, obj in cfg["arms"].items():
            assert obj == ref["arms"][l]
    return ref


def main():
    dest = Path(sys.argv[1])
    raw, *more = parentruns()
    cfg = verify_config(raw)
    demo = cfg["kind"] == "dev"
    ref = quality_reference(raw, demo)
    if demo:
        assert len(more) >= 1
        for run in more:
            assert verify_config(run)["suite"] == "iso"
            total = 0
            for t, path in tasks(run):
                for r in raw_rows(path):
                    if r["arm"] not in ref["arms"]:
                        continue
                    validate_trial(r, ref["cases"][r["id"]][r["arm"]], False)
                    total += 1
            print("dev real requests matched", run.name, total, flush=True)
            assert total == 8 * 34 * len(ref["arms"])
    else:
        (score,) = more
        for d in IND:
            seen = set()
            for t in raw_rows(verified_file(score, d + ".jsonl.gz")):
                i, l = t["id"], t["arm"]
                if i in ref["cases"] and l in ref["arms"]:
                    r = ref["cases"][i][l]
                    assert (i, l) not in seen and r["source"] == d
                    seen.add((i, l))
                    assert (r["group"], r["truth"], r["raw"], r["nt"], r["cache_prompt"]) == (
                        t["group"],
                        t["gold"],
                        t["raw"],
                        t["nt"],
                        t["kv_bytes"],
                    )
                    if d in DEF:
                        assert r["s"] == t["s"] and (r["s"] > t["threshold"]) == t["alarm"]
                    r.update(
                        {
                            k: t[k]
                            for k in (
                                "ok",
                                "alarm",
                                "threshold",
                                "valid",
                                "invalid",
                                "edits",
                                "chars",
                                "natural_yes",
                            )
                            if k in t
                        }
                    )
            assert seen == {
                (i, l) for i, aa in ref["cases"].items() if aa["D"]["source"] == d for l in aa
            }
    atomic(dest / "reference.json", ref)
    write(
        dest / "cohort.csv",
        [
            dict(
                id=i,
                source=aa["D"]["source"],
                category=aa["D"]["category"],
                group=aa["D"]["group"],
                sha=aa["D"]["sha"],
                arms=len(aa),
            )
            for i, aa in ref["cases"].items()
        ],
    )


if __name__ == "__main__":
    main()
