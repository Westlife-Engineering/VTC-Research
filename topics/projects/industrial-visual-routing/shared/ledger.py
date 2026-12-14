"""Join launcher receipts and GPU telemetry by UUID and observed interval.

Sum worker durations including failed, startup, warm-up and recovery intervals.
Concurrent launches on one UUID (early failed development retry) count twice in
the conservative budget. Device statistics are samples, never process counters.
"""

from shared.verify_archive import *
import statistics, bisect, datetime as dt
from shared.resources import status, unixtime, stamp
from shared.evidence import raw_rows


def telemetry(path):
    indexes = defaultdict(list)
    with path.open() as f:
        for row in csv.reader(f, skipinitialspace=True):
            if not row:
                continue
            if len(row) != 8 or "/" not in row[0]:
                raise RuntimeError("Malformed telemetry record " + str(row))
            delta = dt.datetime.fromisoformat(row[0].replace("/", "-") + "+08:00").timestamp()
            d = int(row[1])
            vals = list(map(float, row[3:]))
            indexes[row[2]].append((delta, d, *vals))
    for v in indexes.values():
        assert all(a[0] < b[0] and a[1] == b[1] for a, b in zip(v, v[1:]))
    assert len(indexes) == 8
    return indexes


def peaks(tag, kind):
    run = idrun(tag)
    record = {}
    if tag == "first":
        for item in process_info(tag):
            text = (run / item["log"]).read_text().splitlines()
            record[item["pid"]] = int(text[-2].split()[-1])
        return record
    for p in run.rglob("*.done"):
        v = load(p)
        if "pid" not in v:
            continue
        if kind in ("timing", "sdpa_timing", "host_control"):
            peak = max(x["peak"] for x in raw_rows(p.with_suffix(".jsonl.gz")))
        else:
            peak = v.get("peak_allocated", v.get("peak", 0))
        record[v["pid"]] = max(record.get(v["pid"], 0), peak)
    return record


def time_union(intervals):
    active = 0
    start = None
    prev = None
    busy = Counter()
    edges = defaultdict(int)
    for a, b in intervals:
        assert a <= b
        edges[a] += 1
        edges[b] -= 1
    for t in sorted(edges):
        if prev is not None:
            busy[active] += t - prev
        active += edges[t]
        prev = t
    assert active == 0
    return busy


def ledger(partial=False):
    records, _ = registrations()
    telemetry_file = R / "telemetry.csv"
    gpu = telemetry(telemetry_file)
    times = {device: [r[0] for r in a] for device, a in gpu.items()}
    workers = []
    intervals = defaultdict(list)
    for rid, v in sorted(records.items()):
        if "tag" not in v:
            continue
        tag = v["tag"]
        config = load(local(v["config_uri"]))
        k = config.get("kind", tag)
        table = peaks(tag, k)
        for entry in v["attempts"][0]["workers"]:
            w = dict(experiment=v["experiment_id"], kind=k, **entry)
            w.update(gpu_hours=round(w["gpu_hours"], 9))
            worker = w["pid"]
            u = w["uuid"]
            if u:
                a, b = unixtime(w["start"]), unixtime(w["end"])
                i, j = [bisect.bisect_left(times[u], z) for z in (a, b)]
                samples = gpu[u][i:j]
                assert all(q[1] == w["index"] for q in samples)
                w.update(peak_allocated_bytes=table.get(worker) or None, samples=len(samples))
                if samples:
                    w.update(
                        peak_device_MiB=int(max(r[2] for r in samples)),
                        mean_GPU_pct=round(statistics.mean(r[3] for r in samples), 2),
                        active_samples=sum(r[3] > 0 for r in samples),
                        peak_T_C=max(r[4] for r in samples),
                        mean_W=round(statistics.mean(r[5] for r in samples), 2),
                        median_SM_MHz=statistics.median(r[6] for r in samples),
                    )
                intervals[u].append((a, b))
            workers.append(w)
    cards = []
    unique_time = 0
    for uuid, slots in intervals.items():
        consumed = sum(b - a for a, b in slots)
        lengths = time_union(slots)
        actual = sum(v for k, v in lengths.items() if k)
        unique_time += actual
        sampled = [r for r in workers if r["uuid"] == uuid and r["samples"]]
        cards.append(
            dict(
                index=gpu[uuid][0][1],
                uuid=uuid,
                launches=len(slots),
                worker_hours=round(consumed / 3600, 7),
                duration_union_h=round(actual / 3600, 7),
                overlap_seconds=round(consumed - actual, 3),
                peak_device_MiB=max(x["peak_device_MiB"] for x in sampled),
                peak_T_C=max(x["peak_T_C"] for x in sampled),
            )
        )
    total = sum(v["gpu_hours"] for v in records.values() if "tag" in v)
    assert math.isclose(total, sum(x["gpu_hours"] for x in workers), abs_tol=0.000001)
    assert math.isclose(
        total * 3600,
        sum(b - a for slots in intervals.values() for a, b in slots),
        abs_tol=len(workers) * 0.001,
    )
    shots = [json.loads(l) for l in (R / "resource-readings.jsonl").read_text().splitlines() if l]
    private_bytes = int(
        subprocess.check_output(["du", "--summarize", "--block-size=1", str(R)]).split()[0]
    )
    project_bytes = int(
        subprocess.check_output(["du", "--summarize", "--block-size=1", str(T)]).split()[0]
    )
    free = shutil.disk_usage(R).free / 2**30
    live = [t for t in all_status() if t["state"] in ("queued", "running")]
    if not partial:
        assert not live, live
    end = time.time()
    start = unixtime((R / "start").read_text().strip())
    last = max(unixtime(x["end"]) for x in workers if x["uuid"])
    # Sampling starts after a portion of the first public replay has already run.
    limits = dict(wall_h=96, gpu_h=512, new_GiB=240, free_floor_GiB=100)
    totals = dict(
        start=stamp(start),
        latest_accounting=stamp(end),
        last_GPU_release=stamp(last),
        wall_h=(end - start) / 3600,
        wall_to_release_h=(last - start) / 3600,
        worker_gpu_h=total,
        device_union_h=unique_time / 3600,
        failed_run_gpu_h=sum(x["gpu_hours"] for x in records.values() if x["status"] == "failed"),
        by_experiment={
            f"E{i:03}": sum(
                v["gpu_hours"]
                for v in records.values()
                if v["experiment_id"] == f"E{i:03}" and "tag" in v
            )
            for i in EXP
        },
        card_workers=sum(bool(x["uuid"]) for x in workers),
        private_GiB=private_bytes / 2**30,
        compact_GiB=project_bytes / 2**30,
        max_observed_GiB=max(private_bytes / 2**30, max(t["project_GiB"] for t in shots))
        + project_bytes / 2**30,
        min_observed_free_GiB=min(free, min(t["free_GiB"] for t in shots)),
        threshold_events=[x for x in shots if x["flag"] != "ok"],
        accounting_samples=len(shots),
        telemetry_sha=digest(telemetry_file),
        telemetry_bytes=telemetry_file.stat().st_size,
        telemetry_start=stamp(min(t[0] for t in times.values())),
        telemetry_end=stamp(max(t[-1] for t in times.values())),
        telemetry_lines=sum(map(len, times.values())),
        sample_gaps_over_6s_by_index={
            str(v[0][1]): [
                dict(before=stamp(a[0]), after=stamp(b[0]), gap_s=b[0] - a[0])
                for a, b in zip(v, v[1:])
                if b[0] - a[0] > 6
            ]
            for v in gpu.values()
        },
        limits=limits,
    )
    assert totals["wall_h"] <= 96 and total <= 512 and totals["max_observed_GiB"] <= 240
    if not partial:
        assert math.isclose(shots[-1]["gpu_hours"], total, abs_tol=0.00001)
        write_csv(OUT / "workers.csv", workers)
        write_csv(OUT / "cards.csv", sorted(cards, key=lambda q: q["index"]))
        atomic(OUT / "resources.json", totals)
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true", help="dry-run for completed registrations only")
    args = p.parse_args()
    if not args.partial:
        status(False)
    print(json.dumps(ledger(args.partial), indent=2))
