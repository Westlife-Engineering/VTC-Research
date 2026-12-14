"""Independent order, occupancy and throttling checks for paired timing units.

All phases and warm-ups for one (scale, task, arm, suite, length) stand or fall
together. No latency statistic is used to choose attempts.
"""

from __future__ import annotations
from shared.evidence import *
from shared.resources import stamp
from segment_scope import verify_patch
from shared.driver import pinned
from shared.holdout import check_seal, LOCK
import sys, statistics

REJECT = 8 | 32 | 64 | 128
THERMAL = ("sw_thermal_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown")
FIXED = (0, 1, 16, 64)
SAMPLE = R / "inputs/timing.json"


def labels(scale):
    lock = load(LOCK)
    names = TIME7 + lock["protocol"]["iso"]["timing"] if scale == "7B" else TIME3
    assert names[0] == "D" and len(set(names)) == len(names)
    return names


def required(scale, suite):
    assert scale in ("7B", "3B") and suite in ("main", "segments")
    return {
        (part, arm, n)
        for part in ("reading", "defect")
        for arm in labels(scale)[1:]
        for n in (FIXED if suite == "main" else (0,))
    }


def frozen_cohort():
    table = load(SAMPLE)
    assert table["seed"] == 42 and digest(SAMPLE) == load(LOCK)["inputs"]["inputs/timing.json"]
    seen = set()
    for part, group in table["real"].items():
        assert len(group["timed"]) == 100 and len(group["warm"]) == 10
        for r in group["timed"] + group["warm"]:
            assert r["group"] not in seen
            seen.add(r["group"])
        assert group["fixed"] == [
            sorted(group["timed"], key=lambda r: (math.prod(r["size"]), shash(r["id"])))[49]
        ]
        if part == "defect":
            assert Counter((r["source"], r["truth"]) for r in group["timed"]) == {
                (d, y): n for d, n in (("MVTec", 17), ("VisA", 17), ("KSDD2", 16)) for y in (0, 1)
            }
        else:
            assert part == "reading" and Counter(r["category"] for r in group["timed"]) == {
                "analog": 50,
                "digital": 50,
            }
    assert len(seen) == 220
    return table["real"]


def verify_order(t, rows, suite, cohort):
    part = t["task"]
    assert t["cohort"] == "real" and t["labels"][0] == "D" and len(t["labels"]) == 2
    pair = t["labels"]
    lengths = sorted({p["fixed"] for p in t["protocols"]})
    assert lengths and set(lengths) <= set(FIXED if suite == "main" else [0])
    expected = [
        dict(fixed=n, phase=z, warm=20 if n else 10, count=100)
        for n in lengths
        for z in range(2 if suite == "main" else 1)
    ]
    assert t["protocols"] == expected
    assert len(rows) == t["predictions"] == sum(2 * (x["warm"] + 100) for x in expected)
    events = iter(rows)
    for p in expected:
        n, z = p["fixed"], p["phase"]
        for warm, amount in [(True, p["warm"]), (False, 100)]:
            ids = cohort[part]["fixed"] * amount if n else cohort[part]["warm" if warm else "timed"]
            for seq in range(amount):
                ref = amount - 1 - seq if z and not n else seq
                item = ids[ref]
                for j in (0, 1):
                    r = next(events)
                    assert (r["task"], r["job"], r["id"], r["sha"], r["source"]) == (
                        part,
                        t["name"],
                        item["id"],
                        item["sha"],
                        item["source"],
                    )
                    assert (
                        r["phase"],
                        r["warm"],
                        r["iteration"],
                        r["order"],
                        r["fixed"],
                        r["arm"],
                    ) == (z, warm, seq, j, n, pair[(j + ref + z) % 2])
    assert next(events, None) is None
    if suite == "main":
        for n in lengths:
            for warm in (False, True):
                phase = [
                    [
                        (r["arm"], r["id"], r["iteration"] if n else None)
                        for r in rows
                        if r["phase"] == z and r["fixed"] == n and r["warm"] == warm
                    ]
                    for z in (0, 1)
                ]
                if n:
                    assert phase[1][0::2] == phase[0][1::2] and phase[1][1::2] == phase[0][0::2]
                else:
                    assert phase[1] == phase[0][::-1]
    return lengths


def reason_counts(rows):
    return Counter(w["reasons"] for r in rows for w in (r["before"], r["after"]))


def health(rows, done, tag, suite, scale, t, receipt):
    watch = [v for r in rows for v in (r["before"], r["after"])]
    assert done["affinity"] == pinned(receipt["index"])
    assert done["uuid"] == receipt["uuid"] and done["pid"] == receipt["pid"]
    assert (
        receipt["start"] <= done["start"] < done["end"] <= receipt["end"] and receipt["exit_code"] == 0
    )
    assert done["start"] <= watch[0]["utc"] < watch[-1]["utc"] <= done["end"]
    assert all(v["pids"] == [done["pid"]] for v in watch)
    assert all((r["gpu"], r["pid"], r["scale"]) == (done["uuid"], done["pid"], scale) for r in rows)
    flags = [i for i, r in enumerate(rows) if (r["before"]["reasons"] | r["after"]["reasons"]) & REJECT]
    delta = {
        k: done["counters_after"][k] - done["counters_before"][k] for k in (*THERMAL, "sw_power_cap")
    }
    assert min(delta.values()) >= 0
    # Counters are recorded at the boundaries of the whole job. If a thermal
    # counter advanced we cannot localize it and conservatively reject all lengths.
    inc = sum(delta[k] for k in THERMAL)
    code = (
        "clean"
        if not (flags or inc)
        else "instant+counter"
        if flags and inc
        else "instant"
        if flags
        else "counter"
    )
    reasons = reason_counts(rows)
    return dict(
        tag=tag,
        scale=scale,
        suite=suite,
        task=t["task"],
        arm=t["labels"][1],
        fixed=rows[0]["fixed"],
        job=t["name"],
        start=stamp(watch[0]["utc"]),
        end=stamp(watch[-1]["utc"]),
        card=receipt["index"],
        uuid=done["uuid"],
        pid=done["pid"],
        n=len(rows),
        warm=sum(r["warm"] for r in rows),
        flags=len(flags),
        warm_flags=sum(rows[i]["warm"] for i in flags),
        first_flag=flags[0] if flags else None,
        pid_rechecks=sum(v["initial_pids"] != v["pids"] for v in watch),
        job_thermal_counter_us=inc,
        job_power_cap_us=delta["sw_power_cap"],
        job_sw_thermal_us=delta["sw_thermal_slowdown"],
        job_hw_thermal_us=delta["hw_thermal_slowdown"],
        job_brake_us=delta["hw_power_brake_slowdown"],
        min_sm=min(v["sm"] for v in watch),
        max_temp=max(v["temperature"] for v in watch),
        max_load=max(v["load1"] for v in watch),
        reasons=" ".join(f"{k}={v}" for k, v in sorted(reasons.items())),
        status=code,
    )


def verify_suites(runs):
    check_seal()
    assert runs and len(set(runs)) == len(runs)
    configs = [verify_config(p) for p in runs]
    ref = configs[0]
    assert [c["created"] for c in configs] == sorted(c["created"] for c in configs)
    assert ref["kind"] == "timing" and ref["suite"] in ("main", "segments")
    assert (
        ref["batch"] == 1
        and ref["seed"] == 42
        and ref["dtype"] == "bfloat16"
        and ref["backend"] == "eager"
    )
    for r, cfg in zip(runs, configs, strict=True):
        verify_patch(r,cfg)
        for k in (
            "kind",
            "suite",
            "scale",
            "model",
            "model_dir",
            "interpreter",
            "batch",
            "seed",
            "dtype",
            "backend",
            "base",
            "worker",
            "files",
        ):
            assert cfg[k] == ref[k], (r, k)
        for k in (
            "bench/measure.py",
            "shared/engine.py",
            "shared/routing.py",
            "shared/specs.py",
            "shared/jobs.py",
        ):
            assert cfg["code"][k] == ref["code"][k]
    return ref


def batches(runs):
    ref = verify_suites(runs)
    cohort = frozen_cohort()
    suite, scale = ref["suite"], ref["scale"]
    needed = required(scale, suite)
    complete = set()
    past = {}
    for order, run in enumerate(runs):
        seen = set()
        tag = load(run / "config.json")["tag"]
        for t, path in tasks(run):
            m = load(path.with_name(t["name"] + ".done"))
            assert t["name"] == m["key"]
            receipt = load(
                next(x for x in (run / m["attempt"]).glob("[0-7].json") if load(x)["pid"] == m["pid"])
            )
            rows = list(raw_rows(path))
            lengths = verify_order(t, rows, suite, cohort)
            for n in lengths:
                key = (t["task"], t["labels"][1], n)
                assert key in needed and key not in seen
                seen.add(key)
                payload = [r for r in rows if r["fixed"] == n]
                q = health(payload, m, tag, suite, scale, t, receipt)
                assert q["start"] > past.get(key, "")
                past[key] = q["end"]
                q["run"] = run.name
                q["included"] = int(q["status"] == "clean" and key not in complete)
                if q["included"]:
                    complete.add(key)
                yield key, q, payload
        if order == 0:
            assert seen == needed


def review(runs):
    ledger = []
    clean = set()
    for key, row, _ in batches(runs):
        ledger.append(row)
        if row["included"]:
            assert key not in clean
            clean.add(key)
    possible = required(row["scale"], row["suite"])
    return ledger, possible - clean


def main():
    tags = sys.argv[1:]
    log, missing = review([idrun(t) for t in tags])
    print(
        "health",
        Counter(x["status"] for x in log),
        "by card",
        Counter(x["card"] for x in log if x["flags"]),
        "counters",
        Counter(x["job_thermal_counter_us"] for x in log),
    )
    print("used", sum(x["included"] for x in log), "pending", len(missing), sorted(missing))


if __name__ == "__main__":
    main()
