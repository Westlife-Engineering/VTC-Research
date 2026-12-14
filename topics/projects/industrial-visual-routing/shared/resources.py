"""Read-only process receipts and project-wide wall and storage guard."""

from __future__ import annotations
import datetime as dt, subprocess, time, os, json, sys, math, shutil
from shared.evidence import *

UTC = dt.timezone.utc


def unixtime(x):
    return dt.datetime.fromisoformat(x.replace(",", ".").replace("Z", "+00:00")).timestamp()


def stamp(t):
    return dt.datetime.fromtimestamp(t, UTC).isoformat(timespec="milliseconds")


def process_info(tag):
    run = idrun(tag)
    result = []
    for path in sorted(run.glob("attempt-??/*.log")):
        stem = path.stem
        f = path.with_suffix(".json")
        if f.is_file():
            info = load(f)
            start = info["start"]
            end = info.get("end")
            rc = info.get("exit_code")
            index = info.get("index")
            pid = info["pid"]
            uuid = info.get("uuid", "")
        elif tag in ("first", "replay"):
            text = path.read_text().splitlines()
            if tag == "first":
                _, start, uuid, index, pid = text[0].split()
            else:
                start = text[0]
                uuid = text[1]
                index = stem
                pid = next(l for l in text if l.startswith("load ")).split()[1]
            index = int(index)
            pid = int(pid)
            start = unixtime(start)
            assert text[-1].startswith("exit ")
            _, rc, end = text[-1].split()
            end = unixtime(end)
            rc = int(rc)
        else:
            continue
        result.append(
            dict(
                tag=tag,
                run=run.name,
                attempt=path.parent.name,
                index=index,
                uuid=uuid,
                pid=pid,
                pid_role="launcher" if tag == "first" else "worker",
                start=stamp(start),
                end=stamp(end) if end else "",
                exit=rc,
                gpu_hours=((end or time.time()) - start) / 3600 if uuid else 0.0,
                log=str(path.relative_to(run)),
            )
        )
    return result


def progress(tag):
    run = idrun(tag)
    receipt = run / "complete.json"
    m = process_info(tag)
    end = all(x["end"] for x in m)
    result = (
        "failed"
        if any(x["exit"] for x in m)
        else "finished"
        if m and end and (receipt.exists() or tag in ("first", "replay"))
        else "running"
        if m
        else "queued"
    )
    if tag == "first":
        count = sum(
            int(f.read_text().splitlines()[-2].split()[2]) for f in (run / "attempt-01").glob("*.log")
        )
        total = count
    elif tag == "replay":
        a = [load(f) for f in run.glob("attempt-01/*.done")]
        total = 31987 + 816
        count = sum(o["count"] for o in a)
    else:
        jobs = load(run / "config.json").get("jobs", [])
        total = sum(j["predictions"] for j in jobs)
        if receipt.exists():
            count = load(receipt).get("predictions", 0)
        else:
            count = sum(load(f).get("count", 0) for f in run.glob("outputs/*.done"))
    return dict(
        tag=tag,
        run=run.name,
        state=result,
        rows=count,
        planned=total,
        gpu_hours=sum(x["gpu_hours"] for x in m),
        start=min([x["start"] for x in m], default=""),
        end=max([x["end"] for x in m], default="") if end else "",
    )


def all_status():
    return [progress(p.name[:-3]) for p in sorted(R.glob("*-id"), key=lambda x: x.read_text())]


def status(show=True):
    records = all_status()
    hours = sum(r["gpu_hours"] for r in records)
    wall = (time.time() - unixtime((R / "start").read_text().strip())) / 3600
    used = int(subprocess.check_output(["du", "-s", "-B1", str(R)]).split()[0]) / 1024**3
    free = shutil.disk_usage(R).free / 1024**3
    max_frac = max(hours / 512, wall / 96, used / 240)
    sample = dict(
        utc=stamp(time.time()),
        wall_hours=wall,
        gpu_hours=hours,
        project_GiB=used,
        free_GiB=free,
        budget_fraction=max_frac,
        flag="critical" if max_frac >= 0.9 or free < 100 else "warn" if max_frac >= 0.75 else "ok",
    )
    with (R / "resource-readings.jsonl").open("a") as fp:
        fp.write(json.dumps(sample) + "\n")
    if show:
        for r in records:
            print(r["tag"], r["state"], f"{r['rows']}/{r['planned']}", f"{r['gpu_hours']:.4f}")
        print(json.dumps(sample))
    assert max_frac < 1, sample
    return sample


if __name__ == "__main__":
    status()
