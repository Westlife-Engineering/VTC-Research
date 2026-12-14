"""Read the last complete progress line of live workers without claiming unfinished rows."""

from __future__ import annotations
from shared.resources import *
import csv, statistics
from collections import deque


def tail_lines(p, size=1 << 15):
    if not p.is_file():
        return []
    with p.open("rb") as fp:
        fp.seek(max(0, p.stat().st_size - size))
        data = fp.read().decode("utf-8", errors="ignore")
    return data.split("\n")[1 if len(data) >= size else 0 : -1]


def inspect_stage(tag):
    run = idrun(tag)
    cfg = load(run / "config.json")
    completed = {f.stem: load(f) for f in (run / "outputs").glob("*.done")}
    total = sum(j["predictions"] for j in cfg["jobs"])
    done = sum(x["count"] for x in completed.values())
    timing = cfg["kind"] in ("timing", "sdpa_timing", "host_control")
    now = time.time()
    partial = {}
    statuses = []
    workers = process_info(tag)
    for w in workers:
        if w["end"]:
            continue
        lines = tail_lines(run / w["log"])
        record = dict(
            index=w["index"], pid=w["pid"], state="loading", age=int(now - unixtime(w["start"]))
        )
        for l in lines[::-1]:
            if l.startswith(("start ", "job ", "finished ", "done ")):
                record.update(state="switch", age=int(now - (run / w["log"]).stat().st_mtime))
                break
            if l.startswith("progress "):
                parts = l.split()
                token = parts[2]
                n = int(parts[3 if timing else 4])
                if token not in completed:
                    assert token not in partial
                    partial[token] = n
                record.update(state=token, partial=n, age=int(now - float(parts[1])), last=parts[5])
                break
        statuses.append(record)
    n = done + sum(partial.values())
    elapsed = now - min([unixtime(w["start"]) for w in workers] or [now - 1])
    rate = n / max(elapsed, 1e-6)
    eta = max(total - n, 0) / rate / 3600 if n and statuses else None
    result = dict(
        tag=tag,
        completed=done,
        shards=len(completed),
        target_shards=len(cfg["jobs"]),
        unverified=sum(partial.values()),
        estimated_progress=round(n / total * 100, 2),
        total=total,
        active=len(statuses),
        seconds_since_progress=max([a["age"] for a in statuses] or [0]),
        elapsed_minutes=round(elapsed / 60, 2),
        observed_per_s=round(rate, 2),
        hours_if_rate_unchanged=round(eta, 2) if eta else None,
    )
    return result, statuses


def telemetry():
    tail = tail_lines(R / "telemetry.csv", 1 << 17)
    groups = defaultdict(list)
    for row in csv.reader(tail, skipinitialspace=True):
        if len(row) == 8:
            groups[int(row[1])].append(row)

    def stats(items, column):
        numbers = []
        for r in items[-20:]:
            try:
                numbers.append(float(r[column]))
            except ValueError:
                pass
        return round(statistics.mean(numbers), 1) if numbers else None

    return {
        g: dict(util=stats(a, 4), temperature=stats(a, 5), power_W=stats(a, 6))
        for g, a in sorted(groups.items())
    }


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        info, workers = inspect_stage(tag)
        print(json.dumps(info))
        if os.environ.get("DETAIL"):
            for row in workers:
                print(json.dumps(row))
    print(json.dumps(telemetry()))
    print(json.dumps(status(False)))
