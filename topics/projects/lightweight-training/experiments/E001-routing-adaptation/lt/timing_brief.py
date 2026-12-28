"""Verify the serial timing traces and derive compact *within-run* summaries."""
import argparse
import csv
import io
import json
from pathlib import Path
from statistics import median

from .records import EXP, REGISTER, labels, digest, read
from .timing_panel import arm_order, timing_panel, paired_latency
from .records import matches_run_uri
from .score_io import check


def telemetry(samples, meta, gpu, n):
    expected = [0] + [16*n*i for i in range(37)]
    check([s["progress"] for s in samples] == expected, "missing exclusive-device observation")
    check(all(a["wall_ns"] < b["wall_ns"] for a,b in zip(samples, samples[1:])), "telemetry order")
    for s in samples:
        check(s["index"] == gpu and s["uuid"] == meta["visible"] and
              s["pids"] == [meta["active_pid"]] and "3090" in s["name"], "co-tenancy or device change")
    env = dict(checked=len(samples), uuid=meta["visible"])
    for k in ("temperature.gpu", "power.draw", "clocks.current.sm", "clocks.current.memory"):
        values = [float(s["conditions"][k]) for s in samples]
        for key, val in (("min", min(values)), ("max", max(values))):
            env[k+"_"+key] = val
    return env


def replay(warm, measured, arms, measurements):
    iterator = iter(measurements)
    times, stable, records = {}, {}, {arm: [] for arm in arms}
    for repeat in (-1, 0, 1, 2):
        for i, row in enumerate(warm if repeat == -1 else measured):
            field = row["field"]
            q = row["questions"][field]
            ref, text_length = None, None
            for order, arm in enumerate(arm_order(arms, i, max(0, repeat))):
                v = next(iterator, None)
                check(v is not None, "incomplete measurements")
                expected = dict(arm=arm, index=i, order=order, repeat=repeat, field=field,
                                qid=q["question_id"], answer=q["answer"], generated=1, kr=[16],
                                reference=row["support_view_ids"][0], view=row["view_id"],
                                group_id=row["group_id"], kextra=0)
                check(all(v[key] == value for key, value in expected.items()), "request/order drift")
                check(v["elapsed_ns"] > 0 and 0 < v["baseline_bytes"] <= v["peak_bytes"] <=
                      v["peak_reserved"], "invalid clock or memory")
                check([len(x["idx"]) for x in v["layout"]] == [16, v["kq"]], "unexpected layout")
                if order == 0:
                    ref, text_length = v["layout"][0], v["input_length"] - v["kq"]
                check(v["layout"][0] == ref and text_length == v["input_length"] - v["kq"],
                      "reference or non-query length differs")
                if repeat < 0:
                    continue
                key = (v["qid"], arm)
                fixed = [v[k] for k in ("first_id", "pred", "positions", "layout", "options")]
                check(stable.setdefault(key, fixed) == fixed, "unstable repeat")
                k = (v["qid"], repeat, arm)
                check(k not in times, "duplicate measurement")
                times[k] = v["elapsed_ns"] / 1e6
                records[arm].append(v)
    check(next(iterator, None) is None, "unexpected measurements")
    return records, times


def summarize(d):
    record = read(REGISTER / (d.name+".json"))
    check(record["action"] == "timing" and record["status"] == "passed" and
          matches_run_uri(record, d) and
          digest(d/"evidence.json") == record["evidence"][0]["sha256"], "unregistered timing")
    hashes = read(d/"evidence.json")
    for f in ("config.json", "device.jsonl", "latency.json", "measurements.jsonl",
              "timing_inputs.json", "request.json"):
        check(digest(d/f) == hashes[f]["sha256"], "changed "+f)
    cfg, meta, stats = [read(d/f) for f in ("config.json", "timing_inputs.json", "latency.json")]
    warm, measured, sha = timing_panel()
    check(sha == meta["selection"] == cfg["timing_sha"], "timing panel")
    arms = meta["arms"]
    check(arms == [a["name"] for a in cfg["timing_arms"]] and
          arms == [m["name"] for m in meta["models"]], "arm mismatch")
    env = telemetry([json.loads(line) for line in (d/"device.jsonl").read_text().splitlines()],
                    meta, read(d/"request.json")["gpu"], len(arms))
    check(env["uuid"] == record["hardware"]["uuid"], "different GPU")
    with (d/"measurements.jsonl").open() as f:
        records, times = replay(warm, measured, arms, map(json.loads, f))
    verified = paired_latency(measured, arms, times)
    check(all(stats[k] == val for k,val in verified.items()), "statistics mismatch")
    extra = []
    if cfg["label"] == "T1":
        # Secondary, direct 16 vs 64 contrast on the same paired resamples.
        extra = paired_latency(measured, arms[1:], {k:t for k,t in times.items() if k[2] != arms[0]})["rows"][2:]
    labels = [dict(**r, reference=arms[0], secondary=False) for r in verified["rows"]]
    labels += [dict(**r, reference=arms[1], secondary=True) for r in extra]
    rows = []
    for a, model in zip(cfg["timing_arms"], meta["models"]):
        arm = a["name"]
        q = stats["quality"][arm]
        data = records[arm]
        first = data[:len(measured)]
        check(a["init_sha256"] == model["init_sha256"] and all(r["kq"] == a["k"] for r in data),
              "checkpoint or budget")
        check(q["peak_bytes"] == max(r["peak_bytes"] for r in data) and
              q["peak_reserved"] == max(r["peak_reserved"] for r in data) and
              q["incremental_peak"] == max(r["peak_bytes"] - r["baseline_bytes"] for r in data),
              "memory accounting")
        check(q["n"] == len(first) and q["correct"] == sum(r["pred"] == r["answer"] for r in first)
              and q["length_sum"] == sum(r["input_length"] for r in first), "quality/length")
        for field in ("vis","type","loc","binding"):
            check(q[field+"_n"] == 48 and q[field+"_correct"] == sum(
                  r["pred"] == r["answer"] for r in first if r["field"] == field), "field score")
        def med(key, j):
            return median(r["elapsed_ns"] for r in data if r[key] == j) / 1e6
        order = [med("order",j) for j in range(len(arms))]
        nuisance = dict(order_p50_min=min(order), order_p50_max=max(order),
                        **{"repeat_"+str(j)+"_p50":med("repeat",j) for j in range(3)})
        for r in labels:
            if r["arm"] == arm:
                rows.append(dict(label=cfg["label"], run=d.name, **r, kq=a["k"], kr=16, kextra=0,
                                 generated=1, parameters=model["parameters"], **q, **nuisance, **env))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("T1","T2","T3"))
    args = p.parse_args()
    rows = summarize(labels(args.job)[0])
    text = io.StringIO()
    writer = csv.DictWriter(text, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    target = EXP/"results"/("latency_"+args.job.lower()+".csv")
    if target.exists():
        check(text.getvalue() == target.read_text(), "timing table already present and different")
    else:
        with target.open("x") as f:
            f.write(text.getvalue())
    print(target, digest(target))
    for r in rows:
        print(r["arm"], r["reference"], r["percentile"], *(round(r[k],4) for k in
              ("ms", "delta_ms", "delta_ms_lo", "delta_ms_hi", "speedup", "speedup_lo", "speedup_hi",
               "correct", "order_p50_min", "order_p50_max")))


if __name__ == "__main__":
    main()
