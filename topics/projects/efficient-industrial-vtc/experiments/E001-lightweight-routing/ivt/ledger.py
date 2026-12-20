"""Cross-check finite queues and their outputs. Publish compact job pointers, never predictions."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex

from .estimates import csv_write
from .interruption import receipt, wave_state
from .spec import BASELINE, RUNS, digest, put, read, sha


def raw_uri(path):
    return "ssh://gpu41" + str(path)


def verify_files(folder, state):
    """Check both directions. A file used by a scorer must be in the original receipt."""
    receipt_name = "interrupted.json" if state["rc"] is None else "exit.json"
    actual = {str(p.relative_to(folder)) for p in folder.rglob("*")
              if p.is_file() and "code" not in p.relative_to(folder).parts and p != folder/receipt_name}
    assert {"request.json", "snapshot.json"} <= actual
    assert actual == set(state["files"]), (folder, actual.symmetric_difference(state["files"]))
    for file, (n, val) in state["files"].items():
        path = folder / file
        assert path.stat().st_size == n and sha(path) == val, path


def verify(folder):
    req = read(folder / "request.json")
    state = read(receipt(folder))
    assert req["run_id"] == state["run_id"] == folder.name
    assert req["source"] == digest(read(folder / "snapshot.json"))
    verify_files(folder, state)
    for file, val in read(folder / "snapshot.json").items():
        path = (folder/"code"/file) if "/" in file else RUNS/"provenance"/file
        assert sha(path) == val, path
    if (folder / "bridged_sources.json").exists():
        for file, val in read(folder / "bridged_sources.json").items():
            assert sha(folder / "code" / file) == val, file
    if state["rc"] is None:
        # The filesystem may timestamp an empty, just-created log one clock tick
        # before the request. Establish order from the start event and receipt.
        assert req["start"] < state["stopped_by"] and state["last_file_mtime"] <= state["stopped_by"]
        if req["mode"] == "quality" and state["files"]["output.log"][0] == 0:
            assert set(state["files"]) == {"request.json","snapshot.json","tracked.diff","output.log"}
            state.update(no_inference_output=True)
        state.update(end=state["stopped_by"], seconds=state["stopped_by"] - req["start"])
    assert state["seconds"] == state["end"] - req["start"] and state["seconds"] > 0
    return req, state


def commandline(argv):
    return shlex.join(argv)


def metadata(folder, wave, label):
    req, state = verify(folder)
    assert req["model"] == BASELINE
    if req["mode"] in ("timing", "ablate", "implicit", "bisection") and state["rc"] == 0:
        health = read(folder / "summary.json")["status"]
        rejected = "|".join(k for k, v in health.items() if not v["clean"])
    else:
        rejected = ""
    peaks = [req["disk_free"], state.get("disk_free",req["disk_free"])]
    return dict(job=folder.name, wave=wave, name=label, mode=req["mode"], tag=req["tag"], gpu=req["index"],
                parent=req["parent"], start=req["start"], end=state["end"],
                rc=state["rc"], seconds=round(state["seconds"],6), bytes=state["bytes"], free_min=min(peaks),
                rejected_lengths=rejected, git=req["git"], source=req["source"], exit_sha256=sha(receipt(folder)),
                **(dict(receipt="interrupted.json", supervisor_rc=state["supervisor_rc"],
                        end_is_upper_bound=True, no_inference_output=state.get("no_inference_output",False))
                   if state["rc"] is None else {}))


def scan(partial=False):
    items, registry, counters = [], {}, {}
    for folder in sorted((RUNS / "waves").iterdir()):
        req = read(folder/"requests.json")
        if not (folder / "result.json").is_file() and not (folder / "interrupted.json").is_file():
            if partial:
                continue
            raise ValueError(f"unfinished queue {folder}")
        name = req["name"]
        subset = []
        events = [json.loads(line) for line in (folder/"events.jsonl").read_text().splitlines()]
        state, interrupted = wave_state(folder, req, events)
        events.extend(interrupted)
        ok, started = {}, {}
        precursors = set(req["prior"].values())
        for r in events:
            card = r["gpu"]
            if r["phase"] == "start":
                assert card in req["gpus"] and card not in started
                started[card] = r["tag"]
                continue
            assert r["tag"] == started.pop(card)
            if r["phase"] == "unavailable":
                continue
            assert r["phase"] in ("exit","interrupted")
            assert (r["rc"] is None) == (r["phase"] == "interrupted")
            job = r["job"]
            detail = read(RUNS/"jobs"/job/"request.json")
            tag = r["tag"]
            assert detail["index"] == r["gpu"] and tag == detail["tag"]
            assert [detail["mode"], *detail["args"]] == req["tasks"][tag]
            if r["phase"] == "interrupted":
                starts = [e["at"] for e in events if e["gpu"] == card and e["phase"] == "start" and
                          e["tag"] == tag]
                assert max(starts) <= detail["start"] < r["at"]
            row = metadata(RUNS/"jobs"/job, folder.name, name)
            assert row["rc"] == r["rc"] and job not in registry
            if row["parent"]:
                assert row["parent"] in registry
            if "~" in tag:
                root, label = tag.split("~")
                parents = read(RUNS/"matrix"/(label+".parents.json"))[tag]
                if "health_ancestors" in req:
                    assert req["health_ancestors"][tag] == parents
                assert set(parents) == set(detail["args"][4:])
                for length, jobs in parents.items():
                    for ancestor in jobs:
                        old = read(RUNS/"jobs"/ancestor/"request.json")
                        assert (old["tag"].split("~")[0] == root and old["args"][:4] == detail["args"][:4]
                                and length in old["args"][4:] and old["start"] < row["start"])
                        precursors.add(ancestor)
            if row["rc"] == 0:
                assert tag not in ok
                ok[tag] = job
            registry[job] = folder.name
            items.append(row)
            subset.append(row)
        assert not started and ok == state["complete"]
        attempted = set(ok) | set(state["failed"]) | {r["tag"] for r in interrupted}
        assert attempted | {r[0] for r in state["pending"]} == set(req["tasks"])
        counters[folder.name] = dict(name=name, jobs=len(subset), completed=len(ok), requested=len(req["tasks"]),
                                     seconds=sum(r["seconds"] for r in subset), finished=not (state["pending"] or interrupted),
                                     pending=len(state["pending"]), failed=len(state["failed"]),
                                     releases=sum(r["phase"] == "unavailable" for r in events),
                                     prior=sorted(precursors),
                                     wall_seconds=max(r["at"] for r in events)-min(r["at"] for r in events),
                                     disk_bytes=sum(r["bytes"] for r in subset),
                                     hashes={p.name:sha(p) for p in folder.glob("*") if p.is_file()})
        if interrupted:
            counters[folder.name].update(interrupted=len(interrupted), supervisor_rc=state["supervisor_rc"],
                                         end_is_upper_bound=True)
    for folder in sorted((RUNS/"jobs").iterdir()):
        if folder.name not in registry:
            if partial:
                if not (folder/"exit.json").is_file():
                    continue
                req = read(folder/"request.json")
                if req["mode"] != "smoke" and req["tag"] != "calib-prefix3":
                    continue
            item = metadata(folder, "", "diagnostic")
            assert item["mode"] == "smoke" or item["tag"] == "calib-prefix3"
            items.append(item)
            registry[folder.name] = folder.name
    if not partial:
        assert len({r["job"] for r in items}) == len(list((RUNS/"jobs").iterdir()))
        for key, record in counters.items():
            assert all(registry[p] != key for p in record["prior"])
    per_gpu = {}
    for row in sorted(items, key=lambda x:x["start"]):
        assert per_gpu.get(row["gpu"], 0) <= row["start"]
        per_gpu[row["gpu"]] = row["end"]
    return sorted(items,key=lambda r:r["job"]), counters, registry


def retries(items):
    """One row per rejected predecessor and length. Never infer parents from outcomes."""
    from .queue import lineage
    for d in items:
        tag = d["tag"]
        if not tag or "~" not in tag:
            continue
        root, label = tag.split("~")
        req = read(RUNS/"jobs"/d["job"]/"request.json")
        ancestors = lineage({tag:[req["mode"], *req["args"]]})[tag]
        sidecar = RUNS/"matrix"/(label+".parents.json")
        for length, jobs in ancestors.items():
            for i, old in enumerate(jobs):
                previous = read(RUNS/"jobs"/old/"request.json")
                yield dict(child=d["job"], tag=root, fixed=length, ancestor=old, order=i+1,
                           immediate=i==len(jobs)-1, same_device=previous["device"]==req["device"],
                           in_request=old==req["parent"], manifest=sidecar.name, sha256=sha(sidecar))


def export(out, calibration_only=False):
    items, waves, owners = scan(partial=calibration_only)
    if calibration_only:
        waves = {k:v for k,v in waves.items() if v["name"] in ("cal","cal2","kernels","bridge")}
        items = [r for r in items if not r["wave"] or r["wave"] in waves]
        owners = {r["job"]:owners[r["job"]] for r in items}
    rows = []
    for row in items:
        rec = row.copy()
        for field in ("start", "end"):
            rec[field] = datetime.fromtimestamp(row[field], timezone.utc).isoformat()
        rows.append(rec)
    csv_write(out/"attempts.csv", rows)
    csv_write(out/"retries.csv", list(retries(items)))
    csv_write(out/"waves.csv", [dict(wave=key, **{k:v for k,v in d.items() if k not in ("prior","hashes")})
                                  for key,d in waves.items()])
    put(out/"evidence-map.json", dict(waves=waves, owners=owners, calibration_only=calibration_only))
    print("Jobs",len(items),"process GPU hours",sum(r["seconds"] for r in items)/3600,
          "bytes",sum(r["bytes"] for r in items), "rc", Counter(r["rc"] for r in items))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    export(p.parse_args().out)
