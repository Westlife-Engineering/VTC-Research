"""Record only the project processes' visible GPU UUID and verify their execution receipts."""

from __future__ import annotations
import datetime as dt
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from shared.evidence import R, idrun, digest, load

OBS = R / "inputs/single-device.json"


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def capture(tags):
    start = now()
    cmd = ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"]

    def running():
        return sorted(
            [line.split(", ") for line in subprocess.check_output(cmd, text=True).splitlines()]
        )

    observed = running()
    records = []
    for name in tags:
        run = idrun(name)
        config = load(run / "config.json")
        for p in sorted((run / "attempt-01").glob("[0-7].json")):
            info = load(p)
            pid, uuid = info["pid"], info["uuid"]
            if "end" in info or [uuid, str(pid)] not in observed:
                continue
            process = Path(f"/proc/{pid}")
            assert process.owner() == os.environ["USER"] and str(run) in process.joinpath(
                "cmdline"
            ).read_bytes().decode().split("\0")
            visible = [
                v.decode().split("=", 1)[1]
                for v in process.joinpath("environ").read_bytes().split(b"\0")
                if v.startswith(b"CUDA_VISIBLE_DEVICES=")
            ]
            assert (
                visible == [uuid]
                and sum(s[0] == uuid for s in observed) == sum(s[1] == str(pid) for s in observed) == 1
            )
            records.append(
                dict(
                    tag=name,
                    scale=config["scale"],
                    suite=config["suite"],
                    uuid=uuid,
                    pid=pid,
                    index=info["index"],
                    visible=visible[0],
                    cores=sorted(os.sched_getaffinity(pid)),
                    config=digest(run / "config.json"),
                    run=run.name,
                )
            )
    assert len(records) == 8 and observed == running()
    assert all(len({r[k] for r in records}) == 8 for k in ("uuid", "pid", "index", "visible"))
    assert len({c for r in records for c in r["cores"]}) == sum(len(r["cores"]) for r in records)
    obj = dict(
        start=start,
        end=now(),
        query=cmd,
        observations=sorted(records, key=lambda r: r["index"]),
        command=shlex.join(sys.orig_argv),
        script=digest(Path(__file__)),
    )
    with OBS.open("x") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
    print(OBS, digest(OBS), len(records))


def check():
    obj = load(OBS)
    # The original capture preceded the formatting fix to check() below.
    # Verify that exact collector, including the entire survey and write path.
    current = Path(__file__)
    if obj["script"] != digest(current):
        frozen = idrun("sensitivity") / "snapshot/experiments/E004-deployment-cost/single_device.py"
        assert obj["script"] == digest(frozen)
        assert frozen.read_text().split("def check():")[0] == current.read_text().split("def check():")[0]
    start, end = [dt.datetime.fromisoformat(obj[k]).timestamp() for k in ["start", "end"]]
    result = []
    for r in obj["observations"]:
        root = idrun(r["tag"])
        config = load(root / "config.json")
        v = load(root / "attempt-01" / (str(r["index"]) + ".json"))
        assert root.name == r["run"] and r["config"] == v["config_sha"] == digest(root / "config.json")
        assert r["visible"] == r["uuid"] == v["uuid"] and r["pid"] == v["pid"]
        assert v["start"] <= start <= end <= v["end"] and v["exit_code"] == 0
        assert v["command"][2] == ",".join(str(x) for x in r["cores"])
        assert all(config[k] == r[k] for k in ("suite", "scale", "tag")) and config["batch"] == 1
        fired = [
            j
            for j in load(root / "complete.json")["shards"]
            if load(root / "outputs" / (j["key"] + ".done"))["pid"] == r["pid"]
        ]
        assert fired
        for j in fired:
            path = root / "outputs" / (j["key"] + ".done")
            val = load(path)
            assert (
                digest(path) == j["sha"]
                and val["uuid"] == r["visible"]
                and val["affinity"] == r["cores"]
            )
        result.append(
            dict(
                **{k: v for k, v in r.items() if k != "cores"},
                cores=" ".join(map(str, r["cores"])),
                capture_start=obj["start"],
                capture_end=obj["end"],
                pid_shards=len(fired),
            )
        )
    assert len(result) == 8 and len(set(r["uuid"] for r in result)) == 8
    return result


if __name__ == "__main__":
    if sys.argv[1:]:
        capture(sys.argv[1:])
    else:
        print(len(check()), "live assignments verified against final receipts")
